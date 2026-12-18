const markPaths=["M 1 7 L 9 1 V 4 L 4 8 V 35 H 1 Z", "M 5.7 8 L 14 1 V 3.5 H 21 C 27.2 3.5 31.5 8.1 31.5 14 C 31.5 17.6 29.8 20.7 27.1 22.8 L 23.15 18.85 C 24.1 17.6 24.65 16.1 24.65 14.5 C 24.65 10.45 21.45 7.25 17.5 7.25 C 13.55 7.25 10.35 10.45 10.35 14.5 C 10.35 18.55 13.55 21.75 17.5 21.75 C 18.9 21.75 20.25 21.35 21.35 20.6 L 35 35 H 25.1 L 15.9 25 H 11.4 V 35 H 5.7 Z"]
const positions=[[127,87],[306,39],[506,87],[563,212],[570,363],[481,501],[304,554],[103,486],[68,277]];
function sculpture(angle=.66,tilt=.36,split=0,clock=0,sun=false){
const f=x=>Math.round(x*10)/10,cos=Math.cos,sin=Math.sin,r=cos(angle),s=sin(angle),p=sin(tilt),q=cos(tilt);
let defs='',out='';
function grad(id,list,rad=false,attr=''){
 const kind=rad?'radialGradient':'linearGradient';defs+='<'+kind+' id="'+id+'" '+attr+'>'+list.map((code,i)=>'<stop offset="'+f(100*i/(list.length-1))+'%" stop-color="#'+code.split(':')[0]+'" stop-opacity="'+(code.split(':')[1]||1)+'"/>').join('')+'</'+kind+'>'
}
grad('halo',['BAAE98:.36','8D8275:.16','818181:.05','777777:0'],true)
grad('air',['FFF8E7:.7','FFE8BA:.23','FFDEA8:0'],true)
grad('base',['FFF2D5:.45','D7BD96:.12','BDA385:0'],true)
grad('rim',['FFFFFF','827F79','FBF0DB','666560','FFFCF6','85827D','FFFFFF'])
grad('wall',['FEFEFE','4E4E4F','202020','474645','605E58','8E877E','262626','535353','141414','73716B','F9F5EF'])
grad('lid',['A5A39E','484847','262728','151515','393835','877D6D'],false,'x1="0%" y1="0%" x2="90%" y2="90%"')
grad('glass',['AAA79F','3A3836','827363','F1D9AD','726657','2E2C29','AFABA0'])
grad('pearl',['FFFFFF','FFFCF4','F2DEBF','B79C77','615140','FAE1B9'],true,'cx="36%" cy="28%" r="78%"')
grad('wisp',['EAD6A0:0','FFEECD:.45','FFF3D7:.8','FFEFD4:.2','FFF2DB:0'])
const path=(d,fill='none',stroke='none',weight=1,o=1)=>{out+='<path d="'+d+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+weight+'" opacity="'+o+'"/>'}
const oval=(x,y,a,b,c,st='none',o=1)=>{out+='<ellipse cx="'+f(x)+'" cy="'+f(y)+'" rx="'+f(a)+'" ry="'+f(b)+'" fill="'+c+'" stroke="'+st+'" opacity="'+o+'"/>'}
const d=pts=>'M'+pts.map(v=>v.map(f).join(' ')).join('L')
oval(320,296,320,295,'url(#halo)');oval(320,545,200,29,'url(#base)')
for(let k=0;k<3;k++){
 let orbit=t=>[320+304*cos(t),307+(88+22*k)*sin(t)+cos(t)*(k===2?124:-104+k*26)]
 path(d(Array.from({length:91},(_,i)=>orbit(i*Math.PI/45))),'none','url(#wisp)',k===0?1.25:.75,.53)
 for(let j=0;j<2;j++){let [x,y]=orbit(.65+.54*k+j*3.14+clock*.31);oval(x,y,11,11,'url(#air)');oval(x,y,2.6,2.6,'#FFF5DD')}
}
for(let j=1;j<28;j++)oval(320+293*sin(j*98),290+258*cos(j*67),j%4===0?1.4:.8,j%4===0?1.4:.8,'#F7EBD1','none',.3+.26*sin(j+clock))
function plate(cy,h,a,light,mark){
 const view=(x,z)=>[320+x*r-z*s,cy+(x*s+z*r)*p]
 let ring=[],rad=24
 for(let i=0;i<4;i++)for(let j=0;j<=9;j++){let b=(i+j/9)*Math.PI/2;ring.push(view((i===0||i===3?a-rad:rad-a)+rad*cos(b),(i<2?a-rad:rad-a)+rad*sin(b)))}
 let left=ring.reduce((k,v,i)=>v[0]<ring[k][0]?i:k,0)
 let face=Array.from({length:21},(_,i)=>ring[(left-i+40)%40])
 const offset=k=>face.map(([x,y])=>[x,y+k])
 path(d(face.concat(offset(h).reverse()))+'Z','url(#wall)','url(#rim)',1.2)
 for(let n=1;n<42;n++){
  let x=face[0][0]+(face[20][0]-face[0][0])*n/42,i=face.findIndex(v=>v[0]>=x),a=face[i-1],b=face[i],y=a[1]+(x-a[0])*(b[1]-a[1])/(b[0]-a[0])
  path('M'+f(x)+' '+f(y+2)+'v'+(h-4),'none','#FFF9F0',1.25,f(.19+.13*sin(n*.6+angle*5+clock)))
 }
 path(d(offset(h-3)),'none','url(#rim)',1.3,.78)
 path(d(ring)+'Z',light?'url(#glass)':'url(#lid)','url(#rim)',2)
 path(d(ring.map(([x,y])=>[320+(x-320)*.972,cy+(y-cy)*.965]))+'Z','none','#FFFBEB',.8,.64)
 if(mark){
   const theta=angle-.3,scale=2.48,x=scale*cos(theta),y=scale*sin(theta)
   const matrix=[x,y*p,-y,x*p,320,cy].map(n=>n.toFixed(4)).join(" ")
   out+='<g transform="matrix('+matrix+') translate(-18 -18)">'+markPaths.map((shape,j)=>'<path d="'+shape+'" fill="'+(sun?(j?'#171717':'#674F36'):(j?'#F7F6F2':'#D6C5AC'))+'"/>').join('')+'</g>'
 }
}
plate(419+split*30,27,164,false,false);plate(378+split*23,24,164,true,false)
oval(320,319,178,154,'url(#air)');oval(320,309,70,70,'url(#pearl)','#F5DBB3')
plate(192-split*24,24,164,false,false);plate(149-split*30,27,164,false,true)
if(sun){for(const [a,b] of Object.entries({'BAAE98':'9E8062','A5A39E':'FFFFFF','484847':'EAE7E0','262728':'B8B8B8','151515':'8C9198','393835':'D6C5AC','877D6D':'F7F6F2','4E4E4F':'F7F6F2','202020':'878583','474645':'EAE7E0','141414':'9E8062','FFF3D7':'9E8062','FFEECD':'A89C8C','FFF2D5':'635444','D7BD96':'6E6255','FFF8E7':'D6C5AC','FFFCF4':'F7F6F2','F2DEBF':'C9B89E'}))defs=defs.replaceAll(a,b)}
return '<defs>'+defs+'</defs>'+out
}

function stream(en,light,clock=0,active=-1,ang=0,zoom=1,points=positions,reverse=false){
 const hue=light?'#9E8062':'#E8DFD0',out=[],pts=[];
 points.forEach(([x,y],i)=>{
  let a=x-320,b=y-300,r=Math.cos(ang),s=Math.sin(ang);x=320+zoom*(a*r-b*s);y=300+zoom*(a*s+b*r);
  let v=active===i,ex=x+(320-x)*.55,ey=y+(300-y)*.24,t=(i*.226+clock*.31)%1;if(reverse)t=1-t;
  const xy=(a,b,c)=>Math.round(a*(1-t)**2+2*b*t*(1-t)+c*t*t);
  out.push('<path d="M'+x+' '+y+' Q'+ex+' '+ey+' 320 300" fill="none" stroke="'+hue+'" stroke-width="'+(v?2.6:1.3)+'" opacity="'+(v?1:.45)+'"/><circle cx="'+xy(x,ex,320)+'" cy="'+xy(y,ey,300)+'" r="'+(v?5:3)+'" fill="'+hue+'"/>');pts.push([x,y])
 });return [out.join(''),pts]
}

