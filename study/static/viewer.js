'use strict';
(async()=>{
  const id=location.pathname.split('/').pop();
  const response=await fetch('/api/units/'+encodeURIComponent(id));
  if(!response.ok) throw new Error('Source unavailable');
  const unit=await response.json();const loc=unit.locator;
  document.querySelector('#title').textContent=unit.title+(loc.type==='page'?' · Page '+loc.page:' · '+loc.t0.toFixed(1)+'–'+loc.t1.toFixed(1)+'s');
  const container=document.querySelector('#asset');
  if(loc.type==='page'){
    container.className='page-image';const image=document.createElement('img');image.src=`/api/units/${encodeURIComponent(id)}/asset`;image.alt=`Source page ${loc.page}`;container.append(image);
    const box=document.createElement('div');box.className='highlight';const [x0,y0,x1,y1]=loc.bbox;
    Object.assign(box.style,{left:100*x0/loc.width+'%',top:100*y0/loc.height+'%',width:100*(x1-x0)/loc.width+'%',height:100*(y1-y0)/loc.height+'%'});container.append(box);
  } else {const video=document.createElement('video');video.controls=true;video.src=`/api/units/${encodeURIComponent(id)}/asset#t=${loc.t0},${loc.t1}`;video.addEventListener('loadedmetadata',()=>{video.currentTime=loc.t0;});container.append(video);}
  document.querySelector('#excerpt').textContent=unit.text;
})().catch(e=>{document.querySelector('#title').textContent=e.message;});
