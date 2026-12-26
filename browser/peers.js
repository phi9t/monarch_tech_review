// Only the worker entry point is serialized. Inputs always travel as structured data.
function mailboxPeer() {
  self.onmessage = ({data: module, ports: [port]}) => {
    port.onmessage = ({data: arrivals}) => {
      try {
        const core = new WebAssembly.Instance(module, {}).exports;
        const box = core.mail_open();
        if (box <= 0) throw Error('Cannot open peer mailbox');
        let reply;
        try {
          const released = [];
          for (const [seq, id] of arrivals) {
            const count = core.mail_admit(box, seq, id);
            if (count < 0) throw Error('Peer admission failed');
            for (let n = 0; n < count; n++) {
              const ticket = core.mail_claim(box);
              if (ticket <= 0 || core.mail_complete(box, ticket) !== 1)
                throw Error('Peer ticket mismatch');
              released.push(ticket);
            }
          }
          reply = {released, buffered: core.mail_buffered(box),
            admitted: core.mail_admissions(), received: core.tokio_receives()};
        } finally {
          if (core.mail_close(box) !== 1) throw Error('Peer shutdown failed');
        }
        port.postMessage(reply);
      } catch (error) {
        port.postMessage({error: String(error)});
      } finally {
        port.close();
      }
    };
  };
}

async function runPeer(module, arrivals) {
  const valid = n => Number.isInteger(n) && n > 0 && n <= 0x7fffffff;
  if (!Array.isArray(arrivals) || !arrivals.every(pair =>
    Array.isArray(pair) && pair.length === 2 && pair.every(valid)))
    throw TypeError('Expected [sequence, ticket] pairs of positive signed 32-bit integers');

  const source = '(' + mailboxPeer.toString() + ')()';
  const url = self.location.origin === 'null'
    ? 'data:text/javascript;charset=utf-8,' + encodeURIComponent(source)
    : URL.createObjectURL(new Blob([source], {type: 'text/javascript'}));
  const {port1, port2} = new MessageChannel();
  let worker, timer;
  try {
    worker = new Worker(url);
    return await new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(Error('Peer timed out')), 15000);
      worker.onerror = event => {
        event.preventDefault();
        reject(Error(event.message || 'Peer startup failed'));
      };
      port1.onmessageerror = worker.onmessageerror = () => reject(Error('Peer transfer failed'));
      port1.onmessage = ({data}) => data.error ? reject(Error(data.error)) : resolve(JSON.stringify(data));
      worker.postMessage(module, [port2]);
      port1.postMessage(arrivals);
    });
  } finally {
    clearTimeout(timer);
    port1.close();
    port2.close();
    worker?.terminate();
    if (url.startsWith('blob:')) URL.revokeObjectURL(url);
  }
}
