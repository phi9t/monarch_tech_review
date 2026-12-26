// One lazily initialized memory64 interpreter per physical Monarch process.
// Its heap, modules and tensors are independent of the Pyodide actor runtime.
function trainingBackend({id, port, vaso, files}) {
  let selected, loading;
  async function load(name) {
    if (!id) throw Error('Open a model inside a Monarch process in Workers mode');
    if (!self.crypto?.subtle) throw Error('Use HTTPS or localhost to verify the Wasm64 packages');
    if (name !== 'torch' && name !== 'jax') throw Error('Expected torch or jax');
    port.postMessage({kind:'loading', text:'Loading '+name+' · P'+id});
    const {initializePyjsRuntime} = await import(
      'https://cdn.jsdelivr.net/npm/@derthorsten/pyjs@7.1.0/dist/wasm64.js'
    );
    const urls = [...vaso.common, ...vaso[name]].map(({url,sha256}) => {
      if (!/^[0-9a-f]{64}$/.test(sha256)) throw Error('Missing package digest for '+url);
      return {url:new URL(url, vaso.base).href, sha256};
    });
    const engine = await initializePyjsRuntime({
      urls, verifySha256:true, cache:false,
      env:{OMP_NUM_THREADS:'1', OPENBLAS_NUM_THREADS:'1'},
      print:console.log, printErr:console.warn
    });
    if (engine.pyjsArch !== 'wasm64') throw Error('Expected memory64');
    engine.runPython(files['ml_kernel.py']);
    port.postMessage({kind:'loading', text:'Training · '+name});
    return engine;
  }
  return async (name, request) => {
    if (!loading) {
      selected = name;
      loading = load(name).catch(error => {
        loading = undefined;
        throw error;
      });
    }
    if (selected !== name) throw Error('Use a fresh process mesh to switch frameworks');
    const engine = await loading;
    const result = engine.runPython('_dispatch('+JSON.stringify(request)+')');
    return JSON.stringify({result:JSON.parse(result), source:vaso.source, commit:vaso.commit});
  };
}
