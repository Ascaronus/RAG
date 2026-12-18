'use strict';
const root = document.documentElement;
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const save = (key,value) => { try { localStorage.setItem(key,value); } catch {} };
// A language URL has stable content regardless of browser settings or earlier visits.
const assets = new URL('.', document.currentScript.src);
const requested = new URL(location.href);
const language = requested.searchParams.get('lang');
const selected = all('#choices a').find(link => link.lang === language);
const embedded = $('#ui-strings').textContent;
let lang = root.lang;
let words;
if (embedded) {
  // A Pages build includes the translated HTML and the active UI strings.
  words = JSON.parse(embedded);
  if (language !== null) {
    const target = new URL(selected?.href || location.href);
    requested.searchParams.delete('lang');
    target.search = requested.search;
    target.hash = requested.hash;
    if (target.pathname !== location.pathname) location.replace(target);
    else history.replaceState(null, '', target);
  }
}
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let paused = reduced.matches || Boolean(navigator.connection?.saveData), stage = 0, mode = 0;
const stageNames = ['connectText','indexText','searchText','retrieveText'];
const choices = $('#choices'), nav = $('#navigation');
const scripts = [
  $('#start-code').textContent,
  'docker compose up -d --build\ncurl -sS http://127.0.0.1:8080/health',
  JSON.stringify({mcp:{rag:{type:'remote',url:'http://127.0.0.1:8081/mcp',enabled:true}}},null,2),
  `read -rsp "RAG_API_KEY: " RAG_KEY; echo
curl -sS -X POST http://127.0.0.1:8080/search \\
  -H "x-api-key: $RAG_KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"query":"FastEmbed","top_k":3,"hybrid":true}'
unset RAG_KEY`
];
function showStep(index) {
  stage = index;
  all('#steps button').forEach((b,i) => b.setAttribute('aria-pressed',String(i === stage)));
  $('#explain').textContent = words[stageNames[stage]];
  $('#example').hidden = stage !== 2;
  $('#example').textContent = '“' + words.example + '”';
}
function showMode(index) {
  mode = index;
  all('#modes button').forEach((b,i) => b.setAttribute('aria-pressed', String(i === mode)));
  $('#start-code').textContent = scripts[mode];
  $('#copy').textContent = words.copy;
}
function updateMotion() {
  root.classList.toggle('still',paused);
  $('#motion').classList.toggle('paused',paused);
  $('#motion').setAttribute('aria-label',words[paused?'play':'pause']);
}
function closeMenus() {
  choices.hidden = true;
  nav.classList.remove('open');
  $('#language').setAttribute('aria-expanded','false');
  $('#menu').setAttribute('aria-expanded','false');
}
// A fragment records the last link clicked, not the current reading position.
const landmarks = () => all('.hero, #savings, .actions, .scene, #features, #architecture, #technologies, #integrations, #start, footer');
choices.addEventListener('click', event => {
  const link = event.target.closest('a');
  if (!link || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
  closeMenus();
  if (link.lang === lang) {
    event.preventDefault();
    $('#language').focus({preventScroll:true});
    return;
  }
  const blocks = landmarks();
  const index = scrollY === 0 ? -1 : blocks.findLastIndex(node => node.getBoundingClientRect().top <= 125);
  const position = {
    url: link.href, time: Date.now(), index,
    top: index < 0 ? scrollY : blocks[index].getBoundingClientRect().top,
    bottom: scrollY + innerHeight >= root.scrollHeight - 2,
    expanded: $('#savings').open, stage, mode
  };
  try { sessionStorage.setItem('rag-position',JSON.stringify(position)); } catch {}
});
function restorePosition() {
  let pos;
  try {
    pos = JSON.parse(sessionStorage.getItem('rag-position'));
    sessionStorage.removeItem('rag-position');
  } catch { return; }
  if (!pos || pos.url !== location.href || Date.now()-pos.time > 15000) return;
  $('#savings').open = pos.expanded;
  showStep(pos.stage);
  showMode(pos.mode);
  const move = () => {
    const block = landmarks()[pos.index];
    const y = block ? scrollY + block.getBoundingClientRect().top - pos.top : pos.top;
    scrollTo({top: pos.bottom ? root.scrollHeight : y, behavior:'instant'});
  };
  move();
  const initial = scrollY;
  document.fonts.ready.then(() => { if (scrollY === initial) move(); });
}
$('#language').onclick = () => {
  const open = choices.hidden;
  closeMenus();
  if (open) {
    choices.hidden = false;
    $('#language').setAttribute('aria-expanded','true');
    $('#choices [aria-current=page]').focus({preventScroll:true});
  }
};
$('#menu').onclick = () => {
  const open = !nav.classList.contains('open');
  closeMenus();
  if (open) {
    nav.classList.add('open');
    $('#menu').setAttribute('aria-expanded','true');
    $('nav a').focus({preventScroll:true});
  }
};
document.addEventListener('click', e => { if (!e.target.closest('#picker,#menu')) closeMenus(); });
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    if (!choices.hidden) $('#language').focus();
    else if (nav.classList.contains('open')) $('#menu').focus();
    closeMenus();
  }
});
document.addEventListener('focusin', e => {if (!e.target.closest('header')) closeMenus();});
all('#steps button').forEach((b,i) => b.onclick = () => showStep(i));
all('#modes button').forEach((b,i) => b.onclick = () => showMode(i));
function bindCopy(button,code) {
  let timer;
  button.onclick = async () => {
    let ok = false;
    try { await navigator.clipboard.writeText(code.textContent); ok = true; }
    catch {
      const selection = getSelection();
      selection.selectAllChildren(code);
      try { ok = document.execCommand('copy'); } catch {}
      if (ok) selection.removeAllRanges();
    }
    clearTimeout(timer);
    button.textContent = ok ? words.copied : 'Ctrl / ⌘ + C';
    timer = setTimeout(() => { button.textContent = words.copy; },1700);
  };
}
bindCopy($('#copy'),$('#start-code'));
bindCopy($('#sample-copy'),$('#sample'));
const dialog = $('#walkthrough');
const policy = $('#policy');
const article = $('#policy article');
let policyLoad;
async function openPolicy() {
  if (policy.open) return;
  policy.showModal();
  schedule();
  // The two official texts stay outside the initial download.
  const locale = lang === 'ru' ? 'ru' : 'en';
  article.lang = locale;
  article.replaceChildren();
  try {
    policyLoad ??= fetch(new URL('privacy.json',assets)).then(r=>r.json());
    const rows = await policyLoad;
    for (const row of rows) {
      const el = document.createElement(row.tag);
      el.textContent = row[locale];
      article.append(el);
    }
  } catch { policyLoad = null; } // Repository links remain available offline from the page.
}
$('#privacy').onclick = e => { e.preventDefault(); openPolicy(); };
$('#policy button').onclick = () => policy.close();
policy.addEventListener('close',schedule);

window.addEventListener('hashchange',()=>{ if (location.hash === '#privacy') openPolicy(); });
// Replayable example only. Never contact a visitor's local MCP endpoint.
let step = 0;
function showDemo(n) {
  step = n;
  dialog.dataset.step = String(n);
  $('#lookup').hidden = n !== 1;
  $('#ticket').hidden = n !== 2;
  $('#demo-source').hidden = n === 2;
  $('#demo-text').textContent = [words.demoConnect,words.demoSearch,words.demoResult][n];
  all('#demo-steps button').forEach((button,i) => button.setAttribute('aria-pressed',String(i === n)));
  $('#filename').textContent = ['OpenCode · MCP', 'YouTrack · AUTH-218', 'OpenCode · YouTrack / AUTH-218'][n];
  $('#sample').textContent = [words.ask,words.criteria,words.reply][n];
  $('#sample-copy').textContent = words.copy;
  $('#advance').textContent = n === 2 ? words.restart : words.next;
  $('#mini-core').innerHTML = sculpture(.66 + .36*n,.35,n === 1 ? .8 : .15,0,root.dataset.theme==='light')
    .replaceAll('id="','id="demo-').replaceAll('url(#','url(#demo-');
}
all('#demo-steps button').forEach((button,i) => button.onclick = () => showDemo(i));
$('#ticket').onclick = () => showDemo(1);
$('#advance').onclick = () => showDemo((step + 1) % 3);
$('#demo').onclick = () => {
  showDemo(0);
  dialog.showModal();
  dialog.scrollTop = 0;
  schedule();
};
$('#close').onclick = () => dialog.close();
dialog.addEventListener('click',e => {
  const box = dialog.getBoundingClientRect();
  if (e.target === dialog && (e.clientX < box.left || e.clientX > box.right || e.clientY < box.top || e.clientY > box.bottom)) dialog.close();
});
dialog.addEventListener('close',schedule);

// Reuse the product site's projected plates. Only the SVG drawing changes on a frame.
const model = $('#model'), scene = $('.scene');
let elapsed = 0, last = 0, frame = 0, visible = true, active = -1;
let yaw = 0, pitch = 0, dx = 0, dy = 0, drag = null;
function paint() {
  const light = root.dataset.theme === 'light';
  const angle = .66 + yaw + dx + Math.sin(elapsed*.45)*.108;
  const tilt = .36 + pitch + dy + Math.sin(elapsed*.53)*.021;
  const spread = .16 + .15*Math.sin(elapsed*.8) + (active >= 0 ? .23 : 0);
  model.innerHTML = stream(false,light,elapsed,active)[0] +
    '<g transform="translate(320 300) scale(.726) translate(-320 -300)">' +
    sculpture(angle,tilt,spread,elapsed,light) + '</g>';
}
const frameInterval = 1000 / (navigator.hardwareConcurrency <= 4 || navigator.connection?.saveData ? 15 : 24);
function tick(now) {
  if (now-last >= frameInterval) {
    elapsed += Math.min(.08,(now-last)/1000);
    last = now;
    paint();
  }
  frame = requestAnimationFrame(tick);
}
function schedule() {
  cancelAnimationFrame(frame);
  if (!paused && visible && !document.hidden && !dialog.open && !policy.open) frame = requestAnimationFrame(tick);
}
const themeIcon = $('#theme').innerHTML;
function updateIcon() {
  $('#theme').innerHTML = root.dataset.theme === 'light' ?
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><path d="M21 14A9.4 9.4 0 0 1 10 3a9.3 9.3 0 1 0 11 11Z"/></svg>' : themeIcon;
}
updateIcon();
$('#theme').onclick = () => {
  root.dataset.theme = root.dataset.theme==='light'?'dark':'light';
  save('rag-theme',root.dataset.theme);
  updateIcon();
  paint();
};
$('#motion').onclick = () => { paused = !paused; updateMotion(); schedule(); };
reduced.addEventListener('change',e => {paused = e.matches; updateMotion(); schedule();});
document.addEventListener('visibilitychange',schedule);
if ('IntersectionObserver' in window) new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting;
  schedule();
}).observe(scene);
model.addEventListener('pointerdown',e => {
  drag = [e.clientX,e.clientY,yaw,pitch];
  model.setPointerCapture(e.pointerId);
});
model.addEventListener('pointermove',e => {
  if (drag) {
    yaw = drag[2]+(e.clientX-drag[0])*.009;
    pitch = Math.min(.19,Math.max(-.14,drag[3]+(e.clientY-drag[1])*.002));
    dx = dy = 0;
    if (paused) paint();
  } else if (!paused && e.pointerType==='mouse') {
    dx = (e.offsetX/model.clientWidth-.5)*.34;
    dy = (e.offsetY/model.clientHeight-.5)*.08;
  }
});
model.addEventListener('lostpointercapture',()=>{drag=null;});
model.addEventListener('pointerleave',()=>{dx=dy=0;});
all('.node').forEach((node,i) => {
  for (const event of ['pointerenter','focus','pointerleave','blur']) node.addEventListener(event,()=>{
    active = ['blur','pointerleave'].includes(event) ? -1 : i;
    paint();
  });
  node.onclick = () => {
    all('#sources bdi, #sources span[data-t=other]').forEach((el,j)=>el.classList.toggle('selected',j===(i<6?i:8)));
  };
});
// When docs/ is served directly, use the same JSON files without a build.
async function loadSourceLocale() {
  const code = selected?.lang || 'en';
  const response = await fetch(new URL('locales/'+code+'.json',assets));
  if (!response.ok) throw new Error('Missing locale: '+code);
  words = await response.json();
  lang = root.lang = code;
  root.dir = code === 'ar' ? 'rtl' : 'ltr';
  document.title = words.seo;
  $('meta[name="description"]').content = words.lead;
  all('[data-t]').forEach(el => { el.textContent = words[el.dataset.t]; });
  all('[data-label]').forEach(el => el.setAttribute('aria-label',words[el.dataset.label]));
  $('#language span').textContent = code.toUpperCase();
  $('#language').setAttribute('aria-label',words.language+' · '+words.name);
  if (selected) {
    $('#choices [aria-current]').removeAttribute('aria-current');
    selected.setAttribute('aria-current','page');
  }
  if (code === 'ru') $('#privacy').href = $('#privacy').href.replace('PRIVACY.md','PRIVACY.ru.md');
  showStep(stage);
}
function startPage() {
  restorePosition();
  updateMotion();
  if (location.hash === '#privacy') requestAnimationFrame(openPolicy);
  paint();
  schedule();
}
if (embedded) startPage();
else loadSourceLocale().then(startPage).catch(error => {
  console.error(error);
  if (selected && selected.lang !== 'en') location.replace('./'+location.hash);
});
