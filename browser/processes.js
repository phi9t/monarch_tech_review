// Dedicated worker per physical rank. The controller connects each new pair
// once. After that even nested calls go directly over the pair's MessagePort.
function processBackend(config, core) {
  const me = config.id || 0;
  const channels = new Map(), children = new Map(), pending = new Map();
  const outgoing = new Map();
  const dead = new Map(), encoder = new TextEncoder(), decoder = new TextDecoder();
  let nextPid = 1, nextCall = 1, handle, trace, dropProcess;
  const totals = {tokio_receives:0, mail_admissions:0, mail_completions:0};
  const generation = 1; // Process ids are never recycled within one session.

  // The package belongs to an interpreter. Load before unpickling the first
  // array, including when a live worker predates the controller's first import.
  let numpy;
  function requireNumpy() {
    if (!numpy) {
      numpy = py.loadPackage('numpy').then(() => {
        py.runPython("import numpy");
      }).catch(error => {
        numpy = undefined;
        throw error;
      });
    }
    return numpy;
  }
  function address(pid, actor, id) {
    const len = core.port_format(pid, actor, generation, id);
    const ptr = core.port_buffer();
    return decoder.decode(new Uint8Array(runtime.memory.buffer, ptr, len));
  }
  function matches(msg) {
    const data = encoder.encode(msg.address);
    if (data.length > 128) return false;
    const ptr = core.port_buffer();
    new Uint8Array(runtime.memory.buffer, ptr, data.length).set(data);
    return core.port_matches(me, msg.actor, generation, msg.id, data.length) === 1;
  }
  // No Wasm view survives a call that can grow memory. Transfer only the
  // copied frame, never the module's memory or a Pyodide-owned buffer.
  function packet(input, tag) {
    const ptr = core.packet_reserve(input.byteLength);
    if (ptr < 0) throw Error('Hyperactor payload exceeds 8 MiB');
    new Uint8Array(runtime.memory.buffer, ptr, input.byteLength).set(input);
    const start = tag ? core.packet_encode(tag) : core.packet_decode();
    if (start < 0) throw Error('Invalid Hyperactor frame or payload exceeds 8 MiB');
    const len = core.packet_len();
    return new Uint8Array(runtime.memory.buffer, start, len).slice();
  }
  function send(pid, actor, id, tag, payload) {
    const channel = channels.get(pid);
    if (!channel) throw Error(dead.get(pid) || 'Unknown worker ' + pid);
    const wire = packet(payload, tag);
    const seq = outgoing.get(pid) ?? 0;
    if (seq > 0xffffffff) throw Error('Channel sequence exhausted');
    channel.postMessage({kind:'frame', address:address(pid, actor, id), actor, id, seq, wire, numpy:!!numpy}, [wire.buffer]);
    outgoing.set(pid, seq + 1);
  }
  function request(pid, actor, payload) {
    return new Promise((resolve,reject) => {
      const id = nextCall++;
      if (id > 0xffffffff) throw Error('Request ID exhausted. Restart the kernel.');
      send(pid, actor, id, 1, payload);
      pending.set(id, {pid, actor, resolve, reject});
    });
  }
  function stats() {
    if (!me) return;
    const delta = {};
    for (const name in totals) {
      const count = runtime[name]();
      delta[name] = count - totals[name];
      totals[name] = count;
    }
    config.port.postMessage({kind:'stats', calls, delta});
    for (const name of Object.keys(calls)) calls[name] = 0;
  }
  async function frame(pid, msg) {
    const {actor, id} = msg;
    if (!matches(msg)) throw Error('Wrong Hyperactor destination');
    const payload = packet(msg.wire);
    const tag = core.packet_tag();
    if (tag === 1) {
      try {
        if (msg.numpy) await requireNumpy();
        const response = await handle(pid, actor, payload);
        stats();
        send(pid, actor, id, 2, response);
      } catch (err) {
        if (channels.has(pid)) send(pid, actor, id, 3, encoder.encode(String(err).slice(0,4000)));
      }
    } else {
      const call = pending.get(id);
      if (!call || call.pid !== pid || call.actor !== actor || (tag !== 2 && tag !== 3))
        throw Error('Unexpected Hyperactor response');
      pending.delete(id);
      if (tag === 2) call.resolve(msg.numpy ? requireNumpy().then(() => payload) : payload);
      else call.reject(Error(decoder.decode(payload)));
    }
  }
  function disconnect(pid, reason) {
    dead.set(pid, reason);
    dropProcess?.(pid);
    channels.get(pid)?.close();
    channels.delete(pid);
    outgoing.delete(pid);
    for (const [id, call] of pending) {
      if (call.pid !== pid) continue;
      pending.delete(id);
      call.reject(Error(reason));
    }
  }
  function terminate(pid, status=5, detail='terminated') {
    if (me || !children.has(pid)) return false;
    const child = children.get(pid);
    clearTimeout(child.timeout);
    child.worker.terminate();
    children.delete(pid);
    core.health_update(pid, status, 3);
    const reason = 'Worker ' + pid + ' ' + detail;
    disconnect(pid, reason);
    for (const port of channels.values()) port.postMessage({kind:'dead', pid, reason});
    return true;
  }
  function fault(pid, error) {
    if (me) config.port.postMessage({kind:'fault', detail:String(error)});
    else terminate(pid, 5, String(error));
  }
  function link(pid, port) {
    let expected = 0;
    channels.set(pid, port);
    port.onmessageerror = () => fault(pid, 'MessageChannel decode failed');
    port.onmessage = ({data}) => {
      if (data.kind === 'frame') {
        // Each direction is one ordered stream, including asynchronous replies.
        const verdict = core.wire_accept(expected, data.seq);
        if (verdict === 1) return; // Already delivered.
        if (verdict !== 0) return fault(pid, 'Hyperactor channel sequence gap');
        expected++;
        frame(pid, data).catch(err => fault(pid, err));
      } else if (!pid) {
        if (data.kind === 'link') link(data.pid, data.port);
        if (data.kind === 'dead') disconnect(data.pid, data.reason);
      } else if (!me && children.has(pid)) {
        switch (data.kind) {
          case 'ready':
            clearTimeout(children.get(pid).timeout);
            core.health_update(pid, 2, 2);
            break;
          case 'fault': terminate(pid, 5, data.detail); break;
          case 'loading': postMessage({type:'loading', text:data.text}); break;
          case 'trace': trace(data.json); break;
          case 'stats':
            for (const [name,n] of Object.entries(data.calls)) calls[name] += n;
            for (const name in totals) totals[name] += data.delta[name];
            break;
        }
      }
    };
  }
  function launch() {
    if (me) throw Error('Create process meshes on the controller, or use this_proc() inside an actor');
    if (children.size >= 8) throw Error('Eight live Workers per session. Stop unused process meshes first.');
    const pid = nextPid++;
    if (pid > 4095) throw Error('Process ID exhausted. Restart the kernel.');
    const worker = new Worker(self.location.href, {type:'module', name:'Monarch process '+pid});
    const {port1, port2} = new MessageChannel();
    core.health_update(pid, 1, 1);
    const timeout = setTimeout(()=>terminate(pid, 6, 'startup timed out'), 60000);
    children.set(pid, {worker, timeout});
    worker.onerror = event => {
      event.preventDefault();
      terminate(pid, 5, event.message || 'crashed');
    };
    worker.onmessageerror = () => terminate(pid, 5, 'boot message failed');
    try {
      for (const [peer, edge] of channels) {
        const pair = new MessageChannel();
        edge.postMessage({kind:'link',pid,port:pair.port1}, [pair.port1]);
        port1.postMessage({kind:'link',pid:peer,port:pair.port2}, [pair.port2]);
      }
      link(pid, port1);
      worker.postMessage({type:'boot', id:pid, workers:true, files:config.files,
                          module:config.module, vaso:config.vaso, port:port2}, [port2]);
    } catch (err) {
      terminate(pid, 5, String(err));
      throw err;
    }
    return pid;
  }
  return {
    requireNumpy, is_dead:pid => dead.has(pid), id:me, enabled:config.workers, launch, request, terminate, address,
    event:json => config.port.postMessage({kind:'trace',json}),
    deliveries:() => totals.tokio_receives,
    count:name => totals[name],
    listen(callback, record, drop) {
      dropProcess = drop;
      handle = callback;
      trace = record;
      if (me) {
        link(0, config.port);
        config.port.postMessage({kind:'ready'});
      }
    }
  };
}
