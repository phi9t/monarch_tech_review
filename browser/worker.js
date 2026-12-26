// Each chapter owns its workers. Termination also stops a stuck cell.
let py, run, runtime;
const calls = {mesh:0, mail:0, cast:0, wire:0, duplex:0, tokio:0, packet:0, port:0, health:0};
async function boot(config) {
  const {files, wasm} = config;
  const module = config.module ?? await WebAssembly.compile(Uint8Array.from(atob(wasm), ch=>ch.charCodeAt(0)));
  const instance = await WebAssembly.instantiate(module, {});
  runtime=instance.exports;
  const exports={};
  for(const [name,fn] of Object.entries(instance.exports)){
    if(typeof fn!=='function')continue;
    const family=name.split('_')[0];
    exports[name]=(...args)=>{
      if(family in calls)calls[family]++;
      return fn(...args);
    };
  }
  if(exports.monarch_abi()!==1)throw Error('Incompatible Monarch WebAssembly ABI');
  exports.tokio_peer = text => runPeer(module, JSON.parse(text));
  // Only the host touches the wall clock. The Rust task has reached its
  // oneshot wait before we return the Promise to Python.
  exports.tokio_delay = async (ms, value) => {
    if(!Number.isInteger(ms)||ms<0||ms>60000||!Number.isInteger(value)||value<0||value>0x7fffffff)
      throw RangeError('Expected 0–60000 ms and a nonnegative signed 32-bit value');
    const ticket=exports.tokio_arm();
    if(ticket<=0)throw Error('Could not start the Tokio task');
    const deadline=performance.now()+ms;
    do {
      await new Promise(resolve=>setTimeout(resolve,Math.max(0,Math.ceil(deadline-performance.now()))));
    } while(performance.now()<deadline);
    const delivered=exports.tokio_signal(ticket,value);
    if(delivered!==value)throw Error('The timer task was already closed');
    return delivered;
  };
  self.monarchML = trainingBackend(config);
  self.monarchProcesses = processBackend({files, module, vaso:config.vaso, workers:config.workers, id:config.id, port:config.port}, exports);
  if (config.workers && !config.id) {
    for (const name of ['mail_admissions','mail_completions','tokio_receives']) {
      const local = exports[name];
      exports[name] = () => local() + self.monarchProcesses.count(name);
    }
  }
  self.monarchWasm=Object.freeze(exports);
  let lastError;
  for (const base of [
    'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/',
    'https://cdn.jsdelivr.net/npm/pyodide@314.0.8/'
  ]) {
    try {
      const {loadPyodide} = await import(base + 'pyodide.mjs');
      py = await loadPyodide({indexURL: base});
      break;
    } catch (error) {
      lastError = error;
    }
  }
  if (!py) throw lastError;
  const cwd = py.FS.cwd();
  py.FS.mkdirTree(cwd + '/monarch_numpy');
  py.FS.mkdirTree(cwd + '/zorplex_rl');
  py.FS.mkdirTree(cwd + '/cloudpickle');
  for (const [name, source] of Object.entries(files))
    py.FS.writeFile(cwd + '/' + name, source);
  run = py.runPython(BOOT_CODE);
  if (config.workers) {
    self.monarchProcesses.listen(py.runPython('monarch._receive'), py.runPython('lambda msg: trace(json.loads(msg))'), py.runPython('monarch._drop_process'));
  }
  if (config.id) return;
  postMessage({type:'ready', version:py.runPython("import platform; platform.python_version()")});
}
self.onmessage = async ({data}) => {
  try {
    if (data.type === 'boot') return await boot(data);
    for(const k of Object.keys(calls))calls[k]=0;
    const initial=runtime.tokio_receives()+self.monarchProcesses.deliveries();
    const output = await run(data.code, data.number);
    const delivered=runtime.tokio_receives()+self.monarchProcesses.deliveries()-initial;
    postMessage({type:'result', calls, delivered, ...JSON.parse(output)});
  } catch (error) {
    if (data.port) return data.port.postMessage({kind:'fault',detail:String(error)});
    postMessage({type:'fatal', message:String(error)});
  }
};
