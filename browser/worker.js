// The worker owns one interpreter and one chapter. Termination also stops a stuck cell.
let py, run;
const calls = {mesh:0, mail:0, cast:0, wire:0};
async function boot(files, wasm) {
  // One instance per kernel. Only scalar functions cross the boundary.
  const binary=Uint8Array.from(atob(wasm), ch=>ch.charCodeAt(0));
  const {instance}=await WebAssembly.instantiate(binary, {});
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
  py.FS.mkdirTree(cwd + '/zorplex_rl');
  for (const [name, source] of Object.entries(files))
    py.FS.writeFile(cwd + '/' + name, source);
  run = py.runPython(BOOT_CODE);
  postMessage({type:'ready', version:py.runPython("import platform; platform.python_version()")});
}
self.onmessage = async ({data}) => {
  try {
    if (data.type === 'boot') return await boot(data.files, data.wasm);
    for(const k of Object.keys(calls))calls[k]=0;
    const output = await run(data.code, data.number);
    postMessage({type:'result', calls, ...JSON.parse(output)});
  } catch (error) {
    postMessage({type:'fatal', message:String(error)});
  }
};
