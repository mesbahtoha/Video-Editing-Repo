const {chromium}=require('playwright');const fs=require('fs');const R=require('path').resolve(__dirname,'..')+'/';
const tl=JSON.parse(fs.readFileSync(R+'work/tl.json')),co=JSON.parse(fs.readFileSync(R+'work/co.json'));
const F=n=>`url(data:font/ttf;base64,${fs.readFileSync(R+'fonts/'+n).toString('base64')})`;
const css=`@font-face{font-family:HS;font-weight:700;src:${F('HindSiliguri-Bold.ttf')}}@font-face{font-family:CZ;font-weight:400 900;src:${F('Cinzel.ttf')}}@font-face{font-family:MS;font-weight:100 900;src:${F('Montserrat.ttf')}}
*{margin:0;padding:0;box-sizing:border-box}body{background:transparent;width:1080px;overflow:hidden}`;
const capHTML=`<style>${css}#c{width:1080px;height:260px;display:flex;align-items:center;justify-content:center;gap:0 34px;white-space:nowrap}
.w{font-family:MS,HS;font-weight:800;font-size:78px;line-height:1.35;color:#F5F5DC;-webkit-text-stroke:11px #0D0D0D;paint-order:stroke fill;stroke-linejoin:round;filter:drop-shadow(0 5px 9px rgba(13,13,13,.85))}
.w span.b{font-family:HS;font-weight:700;font-size:1.06em}.w.a{color:#D4AF37;transform:scale(1.03);filter:drop-shadow(0 0 16px rgba(212,175,55,.45)) drop-shadow(0 5px 9px rgba(13,13,13,.9))}</style><div id=c></div>`;
const coHTML=`<style>${css}#k{width:1080px;height:620px;display:flex;flex-direction:column;align-items:center;justify-content:center;position:relative}
#big{font-family:CZ;font-weight:900;white-space:nowrap;line-height:1.12;filter:drop-shadow(0 0 26px rgba(212,175,55,.55)) drop-shadow(0 8px 14px rgba(0,0,0,.95))}
#big i{font-style:normal;padding:.22em 0 .06em;margin:-.22em 0 -.06em;display:inline-block;white-space:pre;background:linear-gradient(180deg,#FFF3C4 0%,#F0D27A 32%,#D4AF37 55%,#8F6B18 100%);-webkit-background-clip:text;color:transparent}
#ln{height:4px;background:linear-gradient(90deg,transparent,#D4AF37 18%,#FFF0B8 50%,#D4AF37 82%,transparent);margin:16px 0 18px;box-shadow:0 0 16px rgba(212,175,55,.7)}
#sm{font-family:MS;font-weight:700;font-size:35px;color:#F5F5DC;white-space:nowrap;text-shadow:0 3px 12px #000,0 0 4px #000,0 0 24px #000}
#sm.L{font-family:CZ;font-weight:900;color:#F5F5DC}</style><div id=k><div id=big></div><div id=ln></div><div id=sm></div></div>`;
(async()=>{const b=await chromium.launch();fs.mkdirSync(R+'work/cap',{recursive:true});fs.mkdirSync(R+'work/co',{recursive:true});
const only=process.env.ONLY?process.env.ONLY.split(',').map(Number):null;
const capPart=async(m)=>{if(only)return;const p=await b.newPage({viewport:{width:1080,height:620}});await p.setContent(capHTML);await p.evaluate(()=>Promise.all([document.fonts.load('700 50px HS','ক'),document.fonts.load('800 50px MS')]));
 for(let g=m;g<tl.caps.length;g+=2){const ws=tl.caps[g].slice(0,-1);for(let a=0;a<ws.length;a++){
  await p.evaluate(([ws,a])=>{const c=document.getElementById('c');c.innerHTML=ws.map((w,i)=>`<div class="w${i==a?' a':''}">`+w[0].replace(/[\u0980-\u09FF\u200c\u200d]+/g,x=>`<span class=b>${x}</span>`)+'</div>').join('');let s=78;const L=[...c.children];const W=()=>L.reduce((q,e)=>q+e.offsetWidth,0)+34*(L.length-1);while(W()>925&&s>40){s-=2;L.forEach(e=>e.style.fontSize=s+'px')}},[ws,a]);
  await p.screenshot({path:R+`work/cap/${g}_${a}.png`,omitBackground:true,clip:{x:0,y:0,width:1080,height:260}})}}};
const coPart=async(n)=>{if(only&&!only.includes(n))return;const [s,e,B,S,st]=co[n];const p=await b.newPage({viewport:{width:1080,height:620}});await p.setContent(coHTML);await p.evaluate(()=>Promise.all([document.fonts.load('900 50px CZ'),document.fonts.load('700 50px MS')]));
 await p.evaluate(([B,S,ST])=>{const g=document.getElementById('big');g.innerHTML=[...B].map(c=>`<i>${c}</i>`).join('');let z=230;g.style.fontSize=z+'px';g.style.letterSpacing='12px';while(g.offsetWidth>880){z-=3;g.style.fontSize=z+'px'}
  const m=document.getElementById('sm');if(ST=='card'&&S.length<13){m.className='L';m.innerHTML=[...S].map(c=>`<i style="font-style:normal">${c}</i>`).join('');let q=170;m.style.fontSize=q+'px';while(m.offsetWidth>880){q-=3;m.style.fontSize=q+'px'}}else{m.textContent=S;m.style.letterSpacing='9px';let q=35;while(m.offsetWidth>880){q-=1;m.style.fontSize=q+'px'}}},[B,S,st]);
 const N=Math.round((e-s)*30);for(let f=0;f<N;f++){await p.evaluate(([t,D])=>{const eo=x=>{x=Math.min(1,Math.max(0,x));return 1-Math.pow(1-x,4)};const L=document.querySelectorAll('#big i');const out=Math.min(1,Math.max(0,(D-t)/.16));
  L.forEach((l,i)=>{const q=eo((t-.03*i)/.42);l.style.opacity=q;l.style.transform=`translateY(${(1-q)*70}px) scale(${1+.5*(1-q)})`;l.style.filter=q<.98?`blur(${(1-q)*14}px)`:'none'});
  document.getElementById('big').style.letterSpacing=(2+10*eo(t/ D))+'px';document.getElementById('ln').style.width=(760*eo((t-.18)/.5))+'px';const r=eo((t-.26)/.4),m=document.getElementById('sm');m.style.opacity=r;m.style.transform=`translateY(${(1-r)*30}px)`;
  const k=document.getElementById('k');k.style.opacity=out;k.style.transform=`scale(${1+.045*t/D})`},[f/30,e-s]);
  await p.screenshot({path:R+`work/co/${n}_${f}.png`,omitBackground:true})}};
await Promise.all([capPart(0),capPart(1),(async()=>{for(let n=0;n<co.length;n+=2)await coPart(n)})(),(async()=>{for(let n=1;n<co.length;n+=2)await coPart(n)})()]);await b.close()})();
