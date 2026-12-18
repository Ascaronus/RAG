'use strict';
const root = document.documentElement;
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const read = key => { try { return localStorage.getItem(key); } catch { return null; } };
const save = (key,value) => { try { localStorage.setItem(key,value); } catch {} };
const query = new URL(location.href).searchParams.get('lang');
const preferred = query || read('rag-lang');
let lang = Object.hasOwn(languages, preferred) ? preferred : 'en';
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
let paused = reduced.matches || Boolean(navigator.connection?.saveData), stage = 0, mode = 0, copying;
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
  $('#explain').textContent = languages[lang][stageNames[stage]];
  $('#example').hidden = stage !== 2;
  $('#example').textContent = '“' + languages[lang].example + '”';
}
function showMode(index) {
  mode = index;
  all('#modes button').forEach((b,i) => b.setAttribute('aria-pressed', String(i === mode)));
  $('#start-code').textContent = scripts[mode];
  $('#copy').textContent = languages[lang].copy;
}
function updateMotion() {
  root.classList.toggle('still',paused);
  $('#motion').classList.toggle('paused',paused);
  $('#motion').setAttribute('aria-label',languages[lang][paused?'play':'pause']);
}
function translate() {
  const words = languages[lang];
  root.lang = lang;
  root.dir = lang === 'ar' ? 'rtl' : 'ltr';
  document.title = 'RAG · ' + words.title + ' ' + words.accent;
  $('meta[name="description"]').content = words.lead;
  all('[data-t]').forEach(el => { el.textContent = words[el.dataset.t]; });
  all('[data-label]').forEach(el => el.setAttribute('aria-label',words[el.dataset.label]));
  $('#language span').textContent = lang.toUpperCase();
  $('#language').setAttribute('aria-label',words.language+' · '+words.name);
  all('#choices button').forEach(b => b.setAttribute('aria-pressed',String(b.lang === lang)));
  $('#privacy').href = 'https://github.com/Ascaronus/RAG/blob/main/PRIVACY'+(lang==='ru'?'.ru':'')+'.md';
  if (lang === 'en') $('[data-t=title]').textContent = words.title.replace('for all your','for\u00a0all\u00a0your');
  showStep(stage);
  showMode(mode);
  updateMotion();
}
function closeMenus() {
  choices.hidden = true;
  nav.classList.remove('open');
  $('#language').setAttribute('aria-expanded','false');
  $('#menu').setAttribute('aria-expanded','false');
}
for (const [code,words] of Object.entries(languages)) {
  const button = document.createElement('button');
  button.textContent = words.name;
  button.lang = code;
  button.dir = 'auto';
  button.onclick = () => {
    lang = code;
    save('rag-lang',lang);
    const url = new URL(location.href);
    url.searchParams.set('lang',lang);
    try { history.replaceState(null,'',url); } catch {}
    closeMenus();
    translate();
    $('#language').focus({preventScroll:true});
  };
  choices.append(button);
}
$('#language').onclick = () => {
  const open = choices.hidden;
  closeMenus();
  if (open) {
    choices.hidden = false;
    $('#language').setAttribute('aria-expanded','true');
    $('#choices [aria-pressed=true]').focus({preventScroll:true});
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
$('#copy').onclick = async () => {
  let ok = false;
  try { await navigator.clipboard.writeText(scripts[mode]); ok = true; }
  catch {
    const selection = getSelection();
    selection.selectAllChildren($('#start-code'));
    try { ok = document.execCommand('copy'); } catch {}
    if (ok) selection.removeAllRanges();
  }
  clearTimeout(copying);
  $('#copy').textContent = ok ? languages[lang].copied : 'Ctrl / ⌘ + C';
  copying = setTimeout(() => { $('#copy').textContent = languages[lang].copy; },1700);
};
const dialog = $('dialog');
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
    policyLoad ??= fetch('./rag-page/privacy.json').then(r=>r.json());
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
if (location.hash === '#privacy') requestAnimationFrame(openPolicy);
window.addEventListener('hashchange',()=>{ if (location.hash === '#privacy') openPolicy(); });
$('#demo').onclick = () => {
  $('dialog img').src = './rag-page/walkthrough.gif';
  dialog.showModal();
  schedule();
};
$('#close').onclick = () => dialog.close();
dialog.addEventListener('click', e => {if (e.target === dialog) dialog.close();});
dialog.addEventListener('close', () => { $('dialog img').removeAttribute('src'); schedule(); });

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
translate();
paint();
schedule();
