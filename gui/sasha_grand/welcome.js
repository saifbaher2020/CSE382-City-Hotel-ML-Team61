export default function(component) {
  const { parentElement, setTriggerValue } = component;
  const gateway = parentElement.querySelector("#sg-gateway");
  if (!gateway) return;
  const enter = gateway.querySelector(".sg-enter");
  const camera = gateway.querySelector(".sg-photo");
  let busy = false;
  let disposed = false;
  let previousOverflow = document.documentElement.style.overflow;
  let flight, dissolve;
  const canvas = gateway.querySelector(".sg-rain-canvas");
  const ctx = canvas.getContext("2d");
  let W=0,H=0,drops=[],ripples=[],last=0,rainId=0,observer;
  function resizeAtmosphere(){
    const bounds=canvas.getBoundingClientRect();
    W=bounds.width;H=bounds.height;
    const dpi=Math.min(window.devicePixelRatio||1,1.5);
    canvas.width=Math.max(1,Math.round(W*dpi));canvas.height=Math.max(1,Math.round(H*dpi));
    if(!ctx)return;
    ctx.setTransform(dpi,0,0,dpi,0,0);
    const count=Math.min(155,Math.floor(W*H/4700));
    drops=Array.from({length:count},()=>({x:Math.random()*W,y:Math.random()*H,v:115+Math.random()*195,l:6+Math.random()*15,a:.09+Math.random()*.28}));
    ripples=Array.from({length:14},()=>({x:Math.random()*W,y:H*(.82+Math.random()*.15),phase:Math.random()}));
  }
  function rainFrame(t){
    if(disposed||!gateway.isConnected)return;
    const dt=last?Math.min((t-last)/1000,.04):0;last=t;
    if(!document.hidden&&!busy&&W>0&&H>0){
      ctx.clearRect(0,0,W,H);
      for(const d of drops){
        d.x-=d.v*.13*dt;d.y+=d.v*dt;
        if(d.y>H+20){d.y=-20;d.x=Math.random()*W;}
        if(d.x<-20)d.x=W+20;
        ctx.strokeStyle='rgba(213,224,229,'+d.a+')';ctx.lineWidth=.65;
        ctx.beginPath();ctx.moveTo(d.x,d.y);ctx.lineTo(d.x-d.l*.13,d.y+d.l);ctx.stroke();
      }
      for(const r of ripples){
        r.phase+=dt*.75;
        if(r.phase>1){r.phase=0;r.x=Math.random()*W;r.y=H*(.82+Math.random()*.15);}
        ctx.strokeStyle='rgba(218,200,166,'+(.20*(1-r.phase))+')';ctx.lineWidth=.7;
        ctx.beginPath();ctx.ellipse(r.x,r.y,2+r.phase*10,.5+r.phase*2,0,0,Math.PI*2);ctx.stroke();
      }
    }
    rainId=requestAnimationFrame(rainFrame);
  }
  function stopAtmosphere(){
    if(rainId)cancelAnimationFrame(rainId);
    if(observer)observer.disconnect();
  }
  if(ctx&&!window.matchMedia('(prefers-reduced-motion: reduce)').matches){
    observer=new ResizeObserver(resizeAtmosphere);observer.observe(canvas);resizeAtmosphere();
    rainId=requestAnimationFrame(rainFrame);
  }

  document.documentElement.style.overflow = "hidden";
  function restoreScroll() {
    document.documentElement.style.overflow = previousOverflow;
  }
  async function openHotel() {
    if (busy || disposed) return;
    busy = true;
    enter.disabled = true;
    gateway.classList.add("crossing");
    if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches && camera.animate) {
      flight = camera.animate([
        {transform:"translate3d(0,-50%,0) scale(1)"},
        {transform:"translate3d(0,-74%,0) scale(3.25)"}
      ], {duration:1750,easing:"cubic-bezier(.32,.04,.18,1)",fill:"both"});
      dissolve = gateway.animate([{opacity:1},{opacity:0}],{
        delay:920,duration:830,easing:"cubic-bezier(.22,.61,.36,1)",fill:"both"
      });
      try { await Promise.all([flight.finished,dissolve.finished]); }
      catch (_) { if (disposed) return; }
    } else { gateway.style.opacity = "0"; }
    if (disposed) return;
    gateway.style.pointerEvents = "none";
    restoreScroll();
    stopAtmosphere();
    setTriggerValue("enter",true);
  }
  function keepFocus(event) {
    if (event.key === "Tab" && !busy) {
      event.preventDefault();
      enter.focus({preventScroll:true});
    }
    if (event.key==="Escape") openHotel();
  }
  enter.addEventListener("click",openHotel);
  gateway.addEventListener("keydown",keepFocus);
  enter.focus({preventScroll:true});
  return () => {
    disposed = true;
    stopAtmosphere();
    enter.removeEventListener("click",openHotel);
    gateway.removeEventListener("keydown",keepFocus);
    if(flight)flight.cancel();
    if(dissolve)dissolve.cancel();
    restoreScroll();
  };
}
