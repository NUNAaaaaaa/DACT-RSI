(()=>{
'use strict';
const $=s=>document.querySelector(s);
const el=(tag,parent,cls='',text='')=>{
 const n=document.createElement(tag);if(cls)n.className=cls;if(text)n.textContent=text;parent.append(n);return n
};
const reduce=matchMedia('(prefers-reduced-motion: reduce)');
// One observer, no scroll handlers, page snapping, or continuous redraw.
const opening=$('#opening'), example=$('#case .answer');
const story=new IntersectionObserver(([entry])=>{
  opening.classList.toggle('reveal',entry.isIntersecting || entry.boundingClientRect.top<0);
},{rootMargin:'0px 0px -41% 0px'});
story.observe(example);
const palette=['#DDC68D','#826932','#8BAFCB','#446D8D','#BF8291','#944F63','#DEA47E','#A65429','#86B7A6','#376F61','#B3BDC5','#687784'];
function ink(img){
 const samples=window.ink?.[img.dataset.srcName];
 if(!samples?.length||reduce.matches)return null;
 const paths=palette.map(()=>'');
 for(let k=1;k<samples.length;k+=3)paths[samples[k+2]]+='M'+samples[k]+' '+samples[k+1]+'h.1';
 const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');
 svg.setAttribute('viewBox','0 0 640 '+samples[0]);svg.setAttribute('aria-hidden','true');
 paths.forEach((d,i)=>{if(!d)return;
  const p=document.createElementNS(ns,'path');p.setAttribute('d',d);p.setAttribute('stroke',palette[i]);p.setAttribute('stroke-width','3.1');p.setAttribute('stroke-linecap','round');svg.append(p)
 });
 return svg
}
function dissolve(parent,img,sign,incoming){
 if(reduce.matches||!img.animate)return;
 const options={duration:350,easing:'ease-in-out',direction:incoming?'reverse':'normal'};
 img.animate([{opacity:1},{opacity:0,offset:.68},{opacity:0}],options);
 const dots=ink(img);if(!dots)return;img.parentElement.append(dots);
 const effect=dots.animate([{opacity:0,transform:'translateY(0)'},{opacity:.86,offset:.4},{opacity:0,transform:'translateY('+sign*12+'%) scale(1.06)'}],options);
 effect.onfinish=effect.oncancel=()=>dots.remove()
}
// A short, one-time transition as a new set of experimental plots comes into view.
if(!reduce.matches && 'IntersectionObserver' in window){
 const arrive=new IntersectionObserver(entries=>{
  for(const row of entries){
   if(!row.isIntersecting)continue;
   arrive.unobserve(row.target);
   const img=row.target.querySelector('img');
   if(img.complete && img.naturalWidth && row.intersectionRatio<.75)
    dissolve(row.target,img,1,true);
  }
 },{threshold:.13});
 document.querySelectorAll('.charts .art,.wide .art').forEach(el=>arrive.observe(el));
}
})();
