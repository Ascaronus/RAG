// Run node scripts/build-pages.cjs after changing docs/index.html or languages.js.
// The English page is also the markup template. No build step at deployment.
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const dir = path.resolve(__dirname, '..', process.argv[2] || 'docs');
const file = name => path.join(dir, name);
const read = name => fs.readFileSync(file(name),'utf8');
const raw = read('rag-page/languages.js').trim();
const languages = JSON.parse(raw.slice(raw.indexOf('{'), raw.lastIndexOf('}')+1));
const codes = Object.keys(languages);
const origin = 'https://ascaronus.github.io/RAG/';
const repo = 'https://github.com/Ascaronus/RAG';
const folder = code => code === 'en' ? '' : code+'/';
const url = code => origin + folder(code);
const regions = {en:'en_US','zh-CN':'zh_CN','zh-TW':'zh_TW',es:'es_ES',ru:'ru_RU',de:'de_DE',fr:'fr_FR',ja:'ja_JP','pt-BR':'pt_BR',ko:'ko_KR',it:'it_IT',tr:'tr_TR',pl:'pl_PL',uk:'uk_UA',ar:'ar_SA'};
const esc = value => value.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const alt = [...codes.map(code=>[code,url(code)]),['x-default',origin]];
const template = read('index.html');
assert.equal(codes.length,15);
assert.match(template,/<!-- SEO -->[\s\S]+<!-- \/SEO -->/);
assert.match(template,/<!-- locales -->[\s\S]*<!-- \/locales -->/);
function metadata(code,words) {
  const title = esc(words.seo), description = esc(words.lead);
  const structured = {
    '@context':'https://schema.org',
    '@type':'WebPage',
    name:words.seo, url:url(code), inLanguage:code, description:words.lead,
    mainEntity:{
      '@type':'SoftwareSourceCode',name:'Ascaronus RAG',codeRepository:repo,
      license:'https://www.apache.org/licenses/LICENSE-2.0',programmingLanguage:'Python',
      description:words.lead, url:repo
    }
  };
  return [
    '<!-- SEO -->',
    '<title>'+title+'</title>',
    '<meta name="description" content="'+description+'">',
    '<meta name="robots" content="index,follow,max-image-preview:large">',
    '<link rel="canonical" href="'+url(code)+'">',
    ...alt.map(([locale,href])=>'<link rel="alternate" hreflang="'+locale+'" href="'+href+'">'),
    '<meta property="og:type" content="website">',
    '<meta property="og:site_name" content="Ascaronus RAG">',
    '<meta property="og:locale" content="'+regions[code]+'">',
    '<meta property="og:url" content="'+url(code)+'">',
    '<meta property="og:title" content="'+title+'">',
    '<meta property="og:description" content="'+description+'">',
    '<meta property="og:image" content="'+origin+'rag-page/social.png">',
    '<meta property="og:image:width" content="1200">',
    '<meta property="og:image:height" content="630">',
    '<meta property="og:image:alt" content="'+title+'">',
    '<meta name="twitter:card" content="summary_large_image">',
    '<meta name="twitter:title" content="'+title+'">',
    '<meta name="twitter:description" content="'+description+'">',
    '<meta name="twitter:image" content="'+origin+'rag-page/social.png">',
    '<script type="application/ld+json">'+JSON.stringify(structured).replaceAll('<','\\u003c')+'</script>',
    '<!-- /SEO -->'
  ].join('\n');
}
for (const code of codes) {
  const words = languages[code];
  const prefix = code === 'en' ? './' : '../';
  const entries = codes.map(key=>'<a lang="'+key+'" hreflang="'+key+'" dir="auto" href="'+prefix+folder(key)+'"'+
    (key === code?' aria-current="page"':'')+'>'+esc(languages[key].name)+'</a>');
  const markup = template
    .replace(/<html [^>]+>/,'<html lang="'+code+'" data-theme="dark" dir="'+(code==='ar'?'rtl':'ltr')+'">')
    .replace(/<!-- SEO -->[\s\S]*?<!-- \/SEO -->/,()=>metadata(code,words))
    .replace(/<!-- locales -->[\s\S]*?<!-- \/locales -->/,()=>['<!-- locales -->',...entries,'<!-- /locales -->'].join('\n'))
    .replace(/(data-t="(\w+)">)[^<]*/g,(_,tag,key)=>tag+esc(words[key]))
    .replace(/(data-label="(\w+)"[^>]*?aria-label=")[^"]*/g,(_,tag,key)=>tag+esc(words[key]+(key==='language'?' · '+words.name:'')))
    .replace(/(<span dir="ltr">)[^<]*(<\/span><svg class="chevron")/,(_,a,b)=>a+code.toUpperCase()+b)
    .replace(/(id="explain">)[^<]*/,(_,tag)=>tag+esc(words.connectText))
    .replace(/(id="motion"[^>]*aria-label=")[^"]*/,(_,tag)=>tag+esc(words.pause))
    .replace(/(id="privacy" href="[^"]+\/)PRIVACY(?:\.ru)?\.md/,(_,tag)=>tag+(code==='ru'?'PRIVACY.ru.md':'PRIVACY.md'))
    .replaceAll('"./rag-page/', '"'+prefix+'rag-page/')
    .replace('One search engine for all your</span>', 'One search engine for\u00a0all\u00a0your</span>');
  assert.equal((markup.match(/aria-current="page"/g)||[]).length,1);
  assert.ok(!markup.includes('undefined'));
  fs.mkdirSync(file(folder(code)),{recursive:true});
  fs.writeFileSync(file(folder(code)+'index.html'),markup);
}
const rows = codes.map(code=>'  <url><loc>'+url(code)+'</loc></url>');
fs.writeFileSync(file('sitemap.xml'),['<?xml version="1.0" encoding="UTF-8"?>',
  '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',...rows,'</urlset>',''].join('\n'));
