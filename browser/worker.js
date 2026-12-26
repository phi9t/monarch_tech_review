// The worker owns one interpreter and one chapter. Termination also stops a stuck cell.
let py, run;
async function boot(files) {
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
    if (data.type === 'boot') return await boot(data.files);
    const output = await run(data.code, data.number);
    postMessage({type:'result', ...JSON.parse(output)});
  } catch (error) {
    postMessage({type:'fatal', message:String(error)});
  }
};
