// Offline inference worker. All assets are served by the bookshelf itself.
'use strict';
importScripts('ort.wasm.min.js');
ort.env.wasm.numThreads=1;
ort.env.wasm.proxy=false;
ort.env.wasm.wasmPaths=new URL('./',self.location.href).href;
let model,lexicon,ids,rate;
async function getFile(url){const res=await fetch(url);if(!res.ok)throw Error('File unavailable');return new Uint8Array(await res.arrayBuffer())}
function unpack(parts){
 const d=new Uint8Array(parts.reduce((n,x)=>n+x.length,0));let pos=0;
 for(const p of parts){d.set(p,pos);pos+=p.length}
 const v=new DataView(d.buffer);pos=0;
 const u32=()=>{let a=v.getUint32(pos,true);pos+=4;return a};
 const size=u32();if(size!==63222030)throw Error('Invalid reader');
 const out=new Uint8Array(size),f=new DataView(out.buffer);let o=0;
 function copy(n){out.set(d.subarray(pos,pos+n),o);pos+=n;o+=n}
 while(pos<d.length){
  let count=u32(),n=u32();copy(count);if(!n)break;
  let a=pos;pos+=n/16;
  for(let j=0;j<n;j+=64){
   const scale=v.getFloat32(a,true);a+=4;
   for(let k=0;k<64;k++){f.setFloat32(o,v.getInt8(pos++)*scale,true);o+=4}
  }
  copy(u32())
 }
 if(o!==size||pos!==d.length)throw Error('Incomplete reader');
 return out
}
async function init(){
 const dic=await fetch('speech.json').then(r=>r.json());lexicon=dic.words;ids=dic.ids;rate=dic.rate;
 const weights=await Promise.all(Array.from({length:dic.parts},(_,i)=>getFile('story-'+i+'.bin')));
 model=await ort.InferenceSession.create(unpack(weights),{executionProviders:['wasm'],graphOptimizationLevel:'all',enableCpuMemArena:false});
}
const weak=new Map(Object.entries({a:'ɐ',an:'ɐn',i:'aɪ',my:'maɪ',can:'kæn',are:'ɑː',was:'wɒz',the:'ðə',of:'ɒv',to:'tə',and:'ænd',in:'ɪn',at:'æt',as:'æz',for:'fə',his:'hɪz',has:'hæz',have:'hæv',had:'hæd',do:'duː',does:'dʌz',that:'ðæt',on:'ɒn',with:'wɪð',from:'fɹɒm',will:'wɪl',would:'wʊd',could:'kʊd',it:'ɪt',your:'jɔː'}));
function clean(t){return t.normalize('NFKC').toLowerCase().replace(/[’‘]/g,"'").replace(/^[^a-z0-9]+|[^a-z0-9]+$/g,'')}
function phonetic(w){
 const x=lexicon[w];if(typeof x==='string')return x;
 const p=w.split(/[-…—–/]|\.{2,}/).filter(Boolean);if(p.length>=2&&p.every(a=>typeof lexicon[a]==='string'))return p.map(a=>lexicon[a]).join(' ');
 return ''
}
function encode(tokens,style){
 const items=tokens.map(clean),ipa=items.map(phonetic);
 if(ipa.some(t=>!t))return null;
 const seq=[1,0],starts=[];
 function add(s){for(const c of s.match(/aɪ|aʊ|ɔɪ|eɪ|oʊ|./gu)||[]){if(ids[c])seq.push(...ids[c],0)}}
 for(let i=0;i<tokens.length;i++){
  let w=items[i],p=ipa[i],s=tokens[i],final=i===tokens.length-1;
  starts.push(seq.length);
  const vowel=/^[ˈˌ]*[ʌɑæɛeɜəʊɪuioɔɒa]/.test(ipa[i+1]||'');
  if(!final&&weak.has(w))p=weak.get(w);
  if(!final&&vowel){
   if(w==='the')p='ði';
   else if(w==='to')p='tuː';
   else if(w==='for')p='fɔːɹ';
   else if(w==='are')p='ɑːɹ'
  }
  
  if(w==='read'&&/^(had|has|have|already)$/.test(items[i-1]))p='ɹˈɛd';
  if(w==='a'&&tokens.length===1)p='ˈeɪ';
  add(p);
  const ending=s.replace(/[\s”’"')\]»]+$/gu,'');
  if(/[?？]/u.test(ending.slice(-3)))add('?');
  else if(/[!！]$/u.test(ending))add('!');
  else if(/[,;:—–，…]$/u.test(ending))add(',');
  else if(final)add(style==='open'?',':'.');
  if(!final)add(' ')
 }
 seq.push(2);return {seq,starts}
}
async function perform(job){
 const {id,tokens,style}=job,enc=encode(tokens,style);
 if(!enc||enc.seq.length>620){postMessage({id,skip:true});return}
 const {seq,starts}=enc, yes=style==='ask',wh=style==='wh',bang=style==='call',tag=style==='tag';
 const scale=bang?1.045:yes?1.16:wh?1.08:tag?.99:1.035;
 const feeds={
  input:new ort.Tensor('int64',BigInt64Array.from(seq,BigInt),[1,seq.length]),
  input_lengths:new ort.Tensor('int64',BigInt64Array.of(BigInt(seq.length)),[1]),
  scales:new ort.Tensor('float32',Float32Array.of(.50,scale,.35),[3])
 };
 const result=await model.run(feeds);
 const raw=result[model.outputNames[0]].data,dur=result[model.outputNames[1]].data;
 if(!raw.length||dur.length!==seq.length)throw Error('Invalid timing');
 let frames=0;const positions=Array.from(dur,d=>{let a=frames;frames+=d;return a});
 const times=starts.map(n=>positions[n]/frames*raw.length/rate);
 let peak=.001;for(const f of raw)peak=Math.max(peak,Math.abs(f));
 if(!Number.isFinite(peak)||peak<.012)throw Error('No reading');
 const pcm=new Float32Array(raw.length),amp=Math.min(5,(tag?.76:.91)/peak);
 for(let i=0;i<pcm.length;i++)pcm[i]=raw[i]*amp;
 const a=shape(pcm,times,rate,style);postMessage({id,times:a.times,rate,pcm:a.pcm},[a.pcm.buffer]);
 for(const x of [...Object.values(feeds),...Object.values(result)])x.dispose?.()
}
let queue=init().then(()=>postMessage({ready:true})).catch(e=>postMessage({failed:String(e).slice(0,180)}));
onmessage=e=>{queue=queue.then(()=>perform(e.data)).catch(err=>postMessage({id:e.data.id,skip:true,message:String(err).slice(0,150)}))};

// Give the final stressed syllable a lift for yes/no questions. Wh-questions
// lead with a strong first word and relax towards the end. Keep the timing
// map aligned with every resampled audio frame, including the closing word.
function shape(pcm,times,rate,style){
 let end=pcm.length-1,start=0;
 while(end>0&&Math.abs(pcm[end])<.009)end--;
 while(start<end&&Math.abs(pcm[start])<.009)start++;
 const edge=end;end=Math.min(pcm.length,end+Math.round(rate*.056));start=Math.max(0,start-Math.round(rate*.035));
 const head=times[0]*rate,tail=times[times.length-1]*rate,len=Math.max(1,edge-head);
 const clamp=x=>Math.max(0,Math.min(1,x)),smooth=x=>{x=clamp(x);return x*x*(3-2*x)};
 const slope=Math.max(head,Math.min(tail+rate*.02,edge-rate*.20));
 const output=new Float32Array(Math.ceil((end-start)*1.25)+4),bounds=[];let j=0,k=0;
 for(let i=start;i<end-1;){
  while(k<times.length&&times[k]*rate<=i)bounds[k++]=j/rate;
  let u=clamp((i-head)/len),v=clamp((i-slope)/Math.max(1,edge-slope)),r=1,a=1;
  if(style==='ask'){r=.998-.031*Math.sin(u*3.14)+.183*smooth(v*1.32);a=.97+.06*v}
  else if(style==='wh'){r=1+.065*(1-smooth(u*2.8))-.022*v;a=.99-.035*u}
  else if(style==='call'){r=1.015+.073*Math.sin((u+.07)*Math.PI)-.055*v;a=1.035+.036*Math.sin(u*3.14)}
  else if(style==='tag'){r=.97+.012*u;a=.96}
  else if(style==='open'){r=1+.048*smooth(v)}
  const base=Math.floor(i);output[j++]=a*(pcm[base]+(pcm[base+1]-pcm[base])*(i-base));i+=r
 }
 while(k<times.length)bounds[k++]=Math.max(0,(j-1)/rate);
 return {times:bounds,pcm:output.slice(0,j)}
}
