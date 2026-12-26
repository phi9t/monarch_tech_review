'use strict';
const $ = selector => document.querySelector(selector);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
};
const escapeHTML = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');

const key = chapter => chapter.name.split('_')[0];
const storage = 'monarch-081-';
const scratch = 'Scratch cell';
const workerCode = [
  'const BOOT_CODE = ' + JSON.stringify($('#kernel').textContent) + ';\n',
  $('#worker').textContent
].join('');
// Chromium restricts module workers with blob:null URLs on file:// pages.
const workerURL = location.protocol === 'file:' ?
  'data:text/javascript;charset=utf-8,' + encodeURIComponent(workerCode) :
  URL.createObjectURL(new Blob([workerCode], {type:'text/javascript'}));
let selectedBackend, course, chapter, index, worker, ready, pending, cells, running, version, edits;
let events = [], timer, current, runs = 0;
const memory = new Map();

function read(id) {
  if (memory.has(id)) return memory.get(id);
  try {return JSON.parse(localStorage.getItem(storage + id))} catch {return null}
}
function write(id, value) {
  memory.set(id, value);
  try {localStorage.setItem(storage + id, JSON.stringify(value))}
  catch {notice('Storage unavailable. Download your edits before closing this tab.')}
}
function notice(message) {
  $('#notice').textContent = message;
  $('#notice').hidden = !message;
}
function button(label, title, action, cls) {
  const b = el('button', cls, label);
  b.title = title;
  b.setAttribute('aria-label', title);
  b.onclick = action;
  return b;
}
function markdown(source) {
  const block = el('section', 'prose');
  for (const chunk of source.split(/\n\s*\n/)) {
    const heading = chunk.match(/^(#{1,3}) /);
    const p = el(heading ? 'h'+heading[1].length : 'p');
    p.innerHTML = escapeHTML(chunk.replace(/^#{1,3} /, ''))
      .replace(/\x60([^\x60]+)\x60/g,'<code>$1</code>')
      .replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>')
      .replace(/\[([^\]]+)\]\((https:\/\/[^"<> )]+)\)/g,'<a href="$2" rel="noopener" target="_blank">$1</a>');
    block.append(p);
  }
  return block;
}
function highlight(code) {
  let pos = 0, rendered = '';
  const tokens = /#[^\n]*|(?:[rfb]{0,2})(?:"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|@\w+|\b(?:import|from|as|for|in|if|else|elif|class|def|return|await|async|with|try|except|finally|raise|assert|and|or|not|is|pass|while|break|continue|None|True|False|yield|lambda)\b|\b\d+(\.\d+)?\b|\b\w+(?=\()/g;
  for (const m of code.matchAll(tokens)) {
    const t = m[0];
    const kind = t[0]==='#' ? 'comment' : /["']/.test(t) ? 'string' :
      /^\d/.test(t) ? 'number' : code[m.index+t.length]==='(' ? 'func' : 'keyword';
    rendered += escapeHTML(code.slice(pos, m.index)) + '<span class="'+kind+'">'+escapeHTML(t)+'</span>';
    pos = m.index + t.length;
  }
  return rendered + escapeHTML(code.slice(pos)) + '\n';
}
function saveEdits() {
  edits = cells.map(c => c.extra || c.input.value !== c.source ? c.input.value : null);
  write(chapter.name, edits);
  write(chapter.name+'-done',false);
  nav();
}
function newCell(title, source, extra=false) {
  const n = cells.length;
  const box = el('section','cell'), bar = el('div','bar'), editor = el('div','editor');
  const input = el('textarea'), syntax = el('pre','syntax'), nums = el('div','nums');
  const out = el('div','out'), stamp = el('span','stamp');
  const cell = {box,input,out,stamp,title,source,extra};
  cells.push(cell);
  input.value = edits[n] ?? source;
  input.setAttribute('aria-label', title);
  input.spellcheck = false;
  input.wrap = 'off';
  input.setAttribute('autocorrect','off');
  input.setAttribute('autocapitalize','off');
  syntax.setAttribute('aria-hidden','true');
  nums.setAttribute('aria-hidden','true');
  out.setAttribute('aria-live','polite');
  function paint() {
    const count = input.value.split('\n').length;
    nums.textContent = Array.from({length:count},(_,i)=>i+1).join('\n');
    syntax.innerHTML = highlight(input.value);
    editor.style.setProperty('--lines',count);
    input.onscroll();
    box.classList.toggle('edited', input.value !== source);
  }
  input.onscroll = () => {syntax.scrollLeft=input.scrollLeft; syntax.scrollTop=input.scrollTop};
  input.oninput = () => {
    paint();
    saveEdits();
    for (const c of cells.slice(n)) {
      if (c.stamp.textContent) c.stamp.textContent='Stale';
      c.box.classList.add('stale');
    }
  };
  input.onkeydown = e => {
    if (e.key === 'Enter' && (e.shiftKey || e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      execute([cell],e.shiftKey);
    } else if (e.key === 'Tab' && !e.shiftKey || e.key === 'Enter') {
      e.preventDefault();
      const prev = input.value.slice(0,input.selectionStart).split('\n').pop();
      const insert = e.key==='Tab' ? '    ' :
        '\n' + prev.match(/^ */)[0] + (prev.trimEnd().endsWith(':') ? '    ' : '');
      if (!document.execCommand('insertText',false,insert)) {
        input.setRangeText(insert,input.selectionStart,input.selectionEnd,'end');
        input.oninput();
      }
    }
  };
  const run = button('▶  Run','Run cell '+(n+1),()=>execute([cell]),'run');
  bar.append(run,el('strong',null,title),el('span','spacer'),stamp);
  if (extra) bar.append(button('×','Remove scratch cell',()=>{
    if (input.value && !confirm('Remove this scratch cell?')) return;
    edits.splice(n,1);
    write(chapter.name,edits);
    render();
  },'remove'));
  else bar.append(button('↶','Restore this cell',()=>{
    if(input.value===source || confirm('Replace this cell with the original code?')){
      input.value=source;
      input.oninput();
    }
  },'undo'));
  paint();
  editor.append(nums,syntax,input);
  box.append(bar,editor,out);
  $('article').append(box);
  return cell;
}
function nav() {
  const node = $('nav');
  const done = course.chapters.filter(ch=>read(ch.name+'-done')).length;
  $('#progress').textContent=done+' of '+course.chapters.length+' chapters run';
  node.replaceChildren();
  course.chapters.forEach((ch,i)=>{
    if(ch.group) node.append(el('h3',null,ch.group));
    const a=el('a');
    a.href='#'+key(ch);
    a.append(el('span',null,key(ch)),el('span',null,ch.title));
    if(i===index)a.setAttribute('aria-current','page');
    if(read(ch.name+'-done'))a.append(el('span','done','✓'));
    a.onclick = () => drawer('menu',false);
    node.append(a);
  });
}
function render() {
  document.querySelectorAll('dialog[open]').forEach(d=>d.close());
  stopSession();
  index = Math.max(0,course.chapters.findIndex(c=>key(c)===location.hash.slice(1)));
  chapter = course.chapters[index];
  cells = [];
  edits = read(chapter.name) || [];
  $('#chapter').textContent = 'Chapter '+key(chapter);
  document.title = chapter.title+' · Monarch';
  $('#read').textContent = $('#reference strong').textContent = chapter.tour ? 'Source tour' : 'Native notebook';
  $('#native').textContent = chapter.tour ? 'Lab source ↗' : 'Source ↗';
  $('#reference .hint').textContent = key(chapter)==='30' ?
    'These excerpts come from the browser port in this repository.' : key(chapter)>='32' ?
    'Follow the implementation from Python calls through worker and Rust adapters in this repository.' : chapter.tour ?
    'Read these excerpts from Monarch 0.8.1 alongside the experiment. Follow each link for the surrounding code on GitHub.' :
    'Read the full marimo lesson here. Run the native code on a compatible host, or close this view to experiment in Python in this tab.';
  const dir=chapter.tour?'browser/lessons/':'notebooks/';
  $('#native').href = 'https://github.com/phi9t/monarch_tech_review/blob/main/'+dir+chapter.name+'.py';
  notice('');
  nav();
  revealChapter();
  $('article').replaceChildren();
  for (const c of chapter.cells) {
    if (c.markdown) $('article').append(markdown(c.source));
    else newCell(c.title,c.source);
  }
  for (const _ of edits.slice(cells.length)) newCell(scratch,'',true);
  $('footer').replaceChildren();
  for (const i of [index-1,index+1]) {
    const link = el('a');
    if (course.chapters[i]) {
      link.href='#'+key(course.chapters[i]);
      link.textContent=i<index?'‹ '+course.chapters[i].title:course.chapters[i].title+' ›';
    }
    $('footer').append(link);
  }
  window.scrollTo(0,0);
  drawer('toggle',false);
  const preferred = selectedBackend || new URLSearchParams(location.search).get('backend');
  $('#backend').value = preferred==='local' ? 'local' : 'workers';
  start(index===0 && edits[0]==null);
}

function status(text, state='') {
  $('#status').textContent=text;
  $('#status').className=state;
}
function busy(state) {
  running=state;
  $('#all').textContent=state?'■  Stop':'▶  Run chapter';
  for(const c of cells) c.input.readOnly=state;
  document.querySelectorAll('.run,.undo,.remove,#add').forEach(b=>b.disabled=state);
}
function stopSession(){
  worker?.terminate();
  worker=null;
  if (pending) pending(null);
  pending=null;
  ready=false;
  runs=0;
  trace([]);
}
function start(demo=false, queue=null) {
  stopSession();
  busy(false);
  for(const c of cells) {
    c.out.replaceChildren();
    c.stamp.textContent='';
    c.box.classList.remove('stale','failed','active');
  }
  notice('');
  status('Loading Python');
  const session = worker = new Worker(workerURL,{type:'module'});
  function fail(message) {
    if(session!==worker)return;
    stopSession();
    busy(false);
    status('Python stopped','error');
    notice(message+' · Check your connection and use ↻ to restart Python.');
  }
  worker.onerror = e => fail(e.message || 'Worker could not start');
  worker.onmessage = ({data})=>{
    if(session!==worker)return;
    if (data.type==='loading' && pending) return status(data.text);
    if (data.type==='fatal') return fail(data.message);
    if (data.type==='ready'){
      ready=true;
      version='Python '+data.version;
      status(version,'ready');
      busy(false);
      if(queue)execute(queue.list,queue.next);
      else if(demo && cells[0].input.value===cells[0].source && !cells[0].input.matches(':focus'))execute([cells[0]]);
    } else if (data.type==='result' && pending) {
      const resolve = pending;
      pending=null;
      resolve(data);
    }
  };
  if(queue)busy(true);
  worker.postMessage({type:'boot',files:course.files,
    vaso:{...course.vaso,base:new URL('.', location.href).href},wasm:course.wasm,workers:$('#backend').value==='workers'});
}
async function execute(list,next=false) {
  if (running) return;
  if (!ready) return start(false,{list,next});
  if (list!==cells) {
    for (const c of cells.slice(cells.indexOf(list[0])+1)) {
      if(c.stamp.textContent)c.stamp.textContent='Stale';
      c.box.classList.add('stale');
    }
  }
  const session = worker;
  busy(true);
  let success=true;
  for(const c of list) {
    c.box.classList.remove('failed','stale');
    c.box.classList.add('active');
    c.stamp.textContent='Running';
    status('Running '+(cells.indexOf(c)+1)+' / '+cells.length);
    c.out.replaceChildren();
    const t=performance.now();
    const result=await new Promise(resolve=>{
      pending=resolve;
      worker.postMessage({code:c.input.value, number:cells.indexOf(c)+1});
    });
    if (!result || session!==worker) return;
    c.box.classList.remove('active');
    c.stamp.textContent='['+(++runs)+']  '+Math.round(performance.now()-t)+' ms';
    if (result.text) c.out.append(el('pre',null,result.text.trimEnd()));
    for (const values of result.charts) c.out.append(chart(values));
    if (result.events.length) {
      trace(result.events);
      const inspect=button('Inspect '+result.events.length+' events','Inspect events',()=>{
        trace(result.events);
        drawer('toggle',true);
      },'inspect');
      c.out.append(inspect);
    }
    const labels={mesh:'Mesh geometry',mail:'Mailboxes',cast:'Cast tree',wire:'Channel protocol',duplex:'Async stream',tokio:'Tokio',packet:'Hyperactor frames',port:'Port IDs',health:'Process health'};
    const counts=Object.entries(result.calls).filter(([,v])=>v>0);
    if(counts.length){
      const stats=el('details','wasm-stats');
      const delivered=result.delivered?'  ·  '+result.delivered+' Tokio '+(result.delivered===1?'delivery':'deliveries'):'';
      stats.append(el('summary',null,'Rust / Wasm  ·  '+counts.reduce((a,[,n])=>a+n,0).toLocaleString()+' calls'+delivered));
      for(const [key,n] of counts)stats.append(el('div',null,labels[key]+' · '+n.toLocaleString()));
      stats.append(el('p',null,'Calls include queries. Tokio deliveries count released handler tickets across this kernel and its process workers. The isolated integer demo has separate counters.'));
      c.out.append(stats);
    }
    if (result.error) {
      c.box.classList.add('failed');
      c.out.append(el('pre','error',result.error));
      if (list.length>1)c.out.scrollIntoView({block:'center'});
      success=false;
      break;
    }
    if(next) cells[cells.indexOf(c)+1]?.input.focus();
  }
  busy(false);
  status(version,'ready');
  if(list===cells || !success){
    write(chapter.name+'-done',success);
    nav();
  }
}
function chart(values) {
  const node=el('div','chart');
  const limit=Math.max(...values.map(v=>Math.abs(v[1])),1e-12);
  for(const [label,value] of values){
    const row=el('div');
    const bar=el('i',value<0?'negative':'');
    bar.style.width=(100*Math.abs(value)/limit)+'%';
    const frame=el('div');
    frame.append(bar);
    row.append(el('span',null,label),frame,el('code',null,+value.toPrecision(5)));
    node.append(row);
  }
  return node;
}
function stopReplay() {
  clearInterval(timer);
  timer=null;
  $('#play').textContent='▶';
}
function label(e) {
  return (e.worker?'P'+e.worker+' · ':'')+e.actor+'['+Object.values(e.rank).join(',')+']';
}
function trace(data) {
  stopReplay();
  events=data;
  $('#play').disabled=$('#step').disabled=!data.length;
  $('#step').max=Math.max(1,data.length);
  current=data.length;
  showEvent();
}
function showEvent(){
  const network=$('#network'), log=$('#log'), detail=$('#detail');
  network.replaceChildren();
  log.replaceChildren();
  detail.replaceChildren();
  $('#step').value=current;
  $('#ticks').textContent=current+' / '+events.length;
  if(!events.length){
    network.append(el('p',null,'Run an actor cell to see its workers and replay the message order.'));
    return;
  }
  const selected=events[current-1];
  const actors=Array.from(new Set(events.map(label)));
  const states=new Map(events.slice(0,current).map(e=>[label(e),e.phase]));
  const at=actors.indexOf(label(selected));
  const slice=actors.slice(Math.floor(at/8)*8,Math.floor(at/8)*8+8);
  const height=42*slice.length+18, mid=height/2;
  let svg='<svg role="img" aria-label="Actor message paths" viewBox="0 0 292 '+height+'">';
  svg+='<rect x="5" y="'+(mid-17)+'" width="80" height="34" rx="6" fill="#172657"/>'+
       '<text x="45" y="'+(mid+4)+'" text-anchor="middle" fill="white">Controller</text>';
  slice.forEach((actor,i)=>{
    const y=30+i*42;
    const phase=states.get(actor);
    const active=actor===label(selected);
    const color=phase==='error'?'#c43329':phase==='reply'?'#087860':phase?'#2e53d8':'#a5afc6';
    svg+='<path d="M85 '+mid+' C125 '+mid+' 109 '+y+' 147 '+y+'" fill="none" stroke="'+
      (active?color:'#adbad7')+'" stroke-width="'+(active?2:1.2)+'"/>'+
      '<rect x="144" y="'+(y-15)+'" width="143" height="30" rx="6" stroke="'+
      (active?color:'#d4dcee')+'" fill="'+(active?'#eff4ff':'white')+'"/>'+
      '<circle cx="156" cy="'+y+'" r="3.5" fill="'+color+'"/>'+
      '<text x="166" y="'+(y+4)+'" fill="#213455">'+escapeHTML(actor.length>17?actor.slice(0,13)+'…'+actor.slice(-3):actor)+'</text>';
  });
  network.innerHTML=svg+'</svg>';
  detail.append(el('strong',selected.phase,selected.phase),el('span',null,label(selected)+(selected.endpoint?'.'+selected.endpoint:'')));
  const first=Math.max(0,Math.min(current-4,events.length-8));
  for(let n=first;n<Math.min(first+8,events.length);n++){
    const e=events[n], row=el('button',n+1===current?'selected':'');
    row.append(el('span',null,n+1),el('span',e.phase,e.phase),el('span',null,label(e)+(e.endpoint?'.'+e.endpoint:'')));
    row.onclick=()=>{stopReplay();current=n+1;showEvent()};
    log.append(row);
  }
}
$('#step').oninput=e=>{stopReplay();current=+e.target.value;showEvent()};
$('#play').onclick=()=>{
  if(timer)return stopReplay();
  if(current===events.length)current=0;
  $('#play').textContent='Ⅱ';
  timer=setInterval(()=>{
    current++;
    showEvent();
    if(current>=events.length)stopReplay();
  },Math.max(65,Math.min(460,7000/events.length)));
};

function download(){
  // Install the embedded Python modules in kernel memory, without writing user files.
  const setup = [
    '# Browser transport for a fresh Python 3.11+ Jupyter kernel',
    'import sys, types',
    'if "monarch" in sys.modules or "zorplex_rl" in sys.modules:',
    '    raise RuntimeError("Restart in an empty kernel before loading the browser port")',
    'exec('+JSON.stringify(course.files['monarch.py'])+', {})',
    'pkg = sys.modules["zorplex_rl"] = types.ModuleType("zorplex_rl")',
    'pkg.__path__ = []',
    'pkg.__package__ = "zorplex_rl"',
    'specs = sys.modules["zorplex_rl.task_specs"] = types.ModuleType("zorplex_rl.task_specs")',
    'exec('+JSON.stringify(course.files['zorplex_rl/task_specs.py'])+', vars(specs))',
    'exec('+JSON.stringify(course.files['zorplex_rl/__init__.py'])+', vars(pkg))',
    ...([...cells].some(c=>c.input.value.includes('monarch_numpy')) ? [
      'if "monarch_numpy" in sys.modules: raise RuntimeError("Restart in a fresh kernel")',
      'arrays = sys.modules["monarch_numpy"] = types.ModuleType("monarch_numpy")',
      'arrays.__path__ = []',
      'arrays.rows = sys.modules["monarch_numpy.rows"] = types.ModuleType("monarch_numpy.rows")',
      'exec('+JSON.stringify(course.files['monarch_numpy/rows.py'])+', vars(arrays.rows))'
    ] : []),
    'def viz(values): print(values)'
  ].join('\n');
  const blocks=[];
  function add(source,md=false){
    const cell={cell_type:md?'markdown':'code',source,metadata:{}};
    if(!md)Object.assign(cell,{execution_count:null,outputs:[]});
    blocks.push(cell);
  }
  add('This export uses the pure Python transport in a fresh CPython 3.11+ kernel. Install NumPy for array chapters. The WebAssembly module is only loaded in the browser edition. Native and Wasm observations use separate branches.',true);
  add(setup);
  let i=0;
  for(const c of chapter.cells){
    if(c.markdown)add(c.source,true);
    else add(cells[i++].input.value);
  }
  for(const c of cells.slice(i))add(c.input.value);
  const data={nbformat:4,nbformat_minor:4,cells:blocks,metadata:{kernelspec:{name:'python3',language:'python',display_name:'Python 3'}}};
  const a=el('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,1)],{type:'application/x-ipynb+json'}));
  a.download=chapter.name+'.ipynb';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
function revealChapter(){
  const pane = $('nav');
  const selected = $('nav a[aria-current]');
  if(!selected || !pane.clientHeight)return;
  if(selected.offsetTop<pane.scrollTop || selected.offsetTop+selected.offsetHeight>pane.scrollTop+pane.clientHeight){
    pane.scrollTop=Math.max(0,selected.offsetTop-100);
  }
}
function drawer(name,open){
  document.body.classList.toggle(name+'-open',open);
  $('#'+name).setAttribute('aria-expanded',String(open));
}
for(const name of ['menu','toggle'])$('#'+name).onclick=()=>{
  const open=!document.body.classList.contains(name+'-open');
  drawer('menu',false);drawer('toggle',false);
  drawer(name,open);
  if(name==='menu' && open)revealChapter();
};
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){drawer('menu',false);drawer('toggle',false)}
});
$('#save').onclick=download;
$('#info').onclick=$('#help').onclick=()=>$('#about').showModal();
document.querySelectorAll('.close').forEach(b=>b.onclick=()=>b.closest('dialog').close());
$('#read').onclick=()=>{
  const reading=$('#reading');
  reading.replaceChildren();
  function codeBlock(source,python=true) {
    const pre=el('pre');
    if(python)pre.innerHTML=highlight(source);
    else pre.textContent=source;
    reading.append(pre);
  }
  for(const item of chapter.native){
    if(!item.markdown) {codeBlock(item.source,!item.lang || item.lang==='py');continue}
    const chunks=item.source.split(/^```(.*)$/m);
    for(let i=0;i<chunks.length;i+=4){
      for(const paragraph of chunks[i].trim().split(/\n\s*\n/)){
        if(!paragraph)continue;
        if(/^\|/m.test(paragraph)) codeBlock(paragraph,false);
        else if(/^([-*]|\d+\.) /m.test(paragraph)){
          for(const line of paragraph.split(/\n(?=(?:[-*]|\d+\.) )/))reading.append(markdown(line));
        } else reading.append(markdown(paragraph));
      }
      if(chunks[i+2]) codeBlock(chunks[i+2].trimEnd(),chunks[i+1].trim()==='python');
    }
  }
  $('#reference').showModal();
  $('#reference').scrollTop=0;
};
$('#add').onclick=()=>{
  const c=newCell(scratch,'',true);
  saveEdits();
  c.input.focus();
};
$('#all').onclick=()=>running?start():start(false,{list:cells});
$('#backend').onchange=()=>{selectedBackend=$('#backend').value;start()};
$('#restart').onclick=()=>start();
$('#reset').onclick=()=>{
  if(confirm('Restore the original chapter and discard your edits and outputs?')){
    write(chapter.name,[]);
    write(chapter.name+'-done',false);
    render();
  }
};
// Search the original lessons, native excerpts and pinned API even while Python is starting.
let reference = [];
const size = 35;
function initSearch(){
  const labs = course.chapters.map(ch => ({
    kind:'Lesson', name:key(ch)+' · '+ch.title, chapter:key(ch),
    summary:ch.cells[0].source.split(/\n\s*\n/)[1] || '',
    content:[...ch.cells,...ch.native].map(c=>c.source).join('\n')
  }));
  reference = [...labs,...course.catalog].map(row=>({
    ...row, text:[row.name,row.summary,row.content,row.signature].join(' ').toLowerCase()
  }));
  const filter = $('#kind');
  for (const [kind,title] of Object.entries({
    All:'All results',Lesson:'Lessons',Export:'Exports',Port:'Port exports',Member:'Members',
    Setting:'Settings',Guide:'Guides',Example:'Examples'
  })) filter.add(new Option(title,kind));
  if (!/Mac|iPad|iPhone/.test(navigator.platform)) $('#find kbd').textContent='Ctrl K';
}
function results(limit=size){
  const query = $('#query').value.toLowerCase().trim();
  const terms = query.split(/\s+/);
  const kind = $('#kind').value;
  const found = reference.filter(row=>
    (kind==='All' || row.kind===kind || (kind==='Port' && row.browser)) &&
    terms.every(term=>row.text.includes(term)));
  function rank(row){
    const name=row.name.toLowerCase();
    if(name===query || name.split('.').pop()===query)return 0;
    if(name.includes(query))return 1;
    if(terms.every(t=>name.includes(t)))return 2;
    return row.kind==='Lesson'?3:4;
  }
  if(query)found.sort((a,b)=>rank(a)-rank(b));
  $('#matches').textContent=found.length ? found.length+' match'+(found.length===1?'':'es') :
    'No matches. Try fewer words or select All results.';
  const box=$('#results');
  box.replaceChildren();
  function labLink(id,text){
    const a=el('a',null,text);
    a.href='#'+id;
    a.onclick=()=>{drawer('menu',false);$('#search').close()};
    return a;
  }
  for(const row of found.slice(0,limit)){
    const item=el('section','hit');
    const meta=el('div','type',row.kind);
    if(row.browser)meta.append(el('span','port','Port'));
    if(row.kind==='Lesson'){
      item.append(meta,labLink(row.chapter,row.name));
    }else{
      const a=el('a',null,row.name+' ↗');
      a.target='_blank';a.rel='noopener';a.href=row.url;
      if(row.chapter)meta.append(labLink(row.chapter,'Related chapter '+row.chapter+' ›'));
      item.append(meta,a);
    }
    if(row.signature)item.append(el('code',null,row.signature));
    item.append(el('p',null,row.summary));
    box.append(item);
  }
  if(found.length>limit){
    box.append(button('Show more','Show more results',()=>results(limit+size),'more'));
  }
}
function search(query=''){
  $('#query').value=query;
  $('#kind').value='All';
  results();
  $('#search').showModal();
  $('#query').focus();
  $('#query').select();
  $('#results').scrollTop=0;
}
$('#query').oninput=$('#kind').onchange=()=>{
  results();
  $('#results').scrollTop=0;
};
$('#find').onclick=()=>search();
document.addEventListener('keydown',e=>{
  if(course && (e.metaKey||e.ctrlKey) && e.key.toLowerCase()==='k'){
    e.preventDefault();
    if($('#reference').open)$('#reference').close();
    if($('#about').open)$('#about').close();
    search();
  }
});
function route(){
  if(location.hash==='#api' || location.hash.startsWith('#api/')){
    if(!chapter)render();
    let term=location.hash.slice(5);
    try{term=decodeURIComponent(term)}catch{}
    search(term);
  }else render();
}
$('#search').onclose=()=>{
  if(location.hash==='#api' || location.hash.startsWith('#api/'))
    history.replaceState(null,'','#'+key(chapter));
};

async function init(){
  const data=Uint8Array.from(atob($('#bundle').textContent),c=>c.charCodeAt(0));
  const stream=new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'));
  course=await new Response(stream).json();
  $('#license').textContent=course.license;
  initSearch();
  window.onhashchange=route;
  route();
}
init().catch(e=>{notice('Could not open the notebook in this browser. '+e);status('Unavailable','error')});
