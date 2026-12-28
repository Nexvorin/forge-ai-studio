'use strict'
// A short-lived, self-contained view. The service and main React window initialize underneath.
const canvas = document.querySelector('canvas')
const ctx = canvas.getContext('2d', { alpha:true })
const logo = document.querySelector('img')
const title = document.querySelector('h1')
const status = document.querySelector('.status')
const progress = document.querySelector('progress')
const caption = document.querySelector('[role=status]')
const button = document.querySelector('button')
let width, height, size, pixel, start, frame, retry, last = 0, readyAt, target, closing, replay
let lastPaint = -Infinity
let skipped = false
let ready = false
let minimal = matchMedia('(prefers-reduced-motion: reduce)').matches
const clamp = x => Math.max(0,Math.min(x,1))
const smooth = x => clamp(x)**2 * (3 - 2*clamp(x))
// Zero velocity and acceleration at either end of the move into the sidebar.
const ease = t => t*t*t*(t*(t*6-15)+10)
const seeds=Float64Array.from({length:310*19},(_,i)=>(Math.sin(31.441*i + .83)*32191.2734 % 1 + 1) % 1)
const rand = i => seeds[i]
const center = () => ({x:width*.5, y:height*.43})
function fit(){
  width=innerWidth
  height=innerHeight
  pixel=Math.min(devicePixelRatio,1.5,1728/width,1080/height)
  lastPaint=-Infinity
  canvas.width=Math.max(1,Math.round(width*pixel))
  canvas.height=Math.max(1,Math.round(height*pixel))
  ctx.setTransform(pixel,0,0,pixel,0,0)
  size=Math.min(height*.39,width*.33)
  logo.style.width=(size*320/360)+'px'
  logo.style.height=size+'px'
}
function dot(x,y,r,alpha,bright=false){
  ctx.fillStyle=bright?'#f6e0ff':'#ac58ff'
  ctx.globalAlpha=clamp(alpha)
  ctx.beginPath()
  ctx.arc(x,y,r,0,2*Math.PI)
  ctx.fill()
  ctx.globalAlpha=1
}
function yAt(i, t, u, side) {
  const fall=(1-u)**1.24
  const spread=height*(side===1?.13:.245)*fall
  return height*.43+spread*(Math.sin(u*5.6+i*.72+t*.65+side*2)*.74+Math.cos(u*11+i*.32-t*.7)*.34)
}
// Wave phases and their amplitude envelopes are invariant under resizing.
function filament(i, count, side){
  return Array.from({length:count+1},(_,j)=>{
    const u=j/count
    const a=5.6*u+.72*i+side*2, b=11*u+.32*i
    const k=(side===1?.13:.245)*(1-u)**1.24
    return [u,k*.74*Math.sin(a),k*.74*Math.cos(a),k*.34*Math.cos(b),k*.34*Math.sin(b)]
  })
}
const bundles=[-1,1].map(side=>({side,lines:Array.from({length:62},(_,i)=>
  i<42 ? filament(i*.128,54,side) : filament(2.5+.019*(i-42),60,side))}))
function network(t,opacity) {
  const ca=Math.cos(t*.65),sa=Math.sin(t*.65),cb=Math.cos(t*.7),sb=Math.sin(t*.7)
  const step=Math.max(.65,height/920)
  ctx.globalCompositeOperation='lighter'
  for(const {side,lines} of bundles){
    const distance=width*.5-size*(side<0?.42:.185)
    const xAt=u=>side<0 ? u*distance : width-u*distance
    for(let i=0;i<lines.length;i++){
      ctx.beginPath()
      const line=lines[i]
      for(let j=0;j<line.length;j++){
        const p=line[j]
        const x=xAt(p[0]),y=height*(.43+p[1]*ca+p[2]*sa+p[3]*cb+p[4]*sb)
        if(!j)ctx.moveTo(x,y)
        else ctx.lineTo(x,y)
      }
      ctx.strokeStyle=i<42?'#993fff':'#a342fd'
      ctx.globalAlpha=opacity*(i>=42?.086:i%8===0?.48:.072)
      ctx.lineWidth=(i>=42?.85:i%8===0?1.45:.74)*step
      ctx.stroke()
    }
    ctx.globalAlpha=1
    const nodes=[]
    ctx.beginPath()
    for(let i=0;i<45;i++){
      const u=(i+rand(i+9)*2)/47
      const x=xAt(u),y=yAt(i%7,t,u,side)
      nodes.push([x,y])
      for(const j of [i-2,i-5]){
        if(j>=0 && Math.abs(y-nodes[j][1])<height*.16){
          ctx.moveTo(x,y);ctx.lineTo(...nodes[j])
        }
      }
    }
    ctx.lineWidth=.85*step
    ctx.strokeStyle='rgba(152,74,255,'+opacity*.33+')'
    ctx.stroke()
    for(const [i,[x,y]] of nodes.entries()){
      const pulse=smooth(1-Math.abs(i/45-(t*.53)%1)*9)
      const r=step*(.7+rand(23*i)*1.75+pulse*1.9)
      dot(x,y,r*3.1,opacity*(.06+pulse*.11))
      dot(x,y,r,opacity*(.52+.37*rand(i)+pulse*.11),i%4===0)
    }
    for(let i=0;i<4;i++){
      const u=(t*.53+i*.25)%1
      const x=xAt(u), y=yAt(i*1.26,t,u,side)
      const glow=ctx.createRadialGradient(x,y,0,x,y,step*29)
      glow.addColorStop(0,'rgba(249,202,255,'+opacity*.87+')')
      glow.addColorStop(.21,'rgba(152,51,255,'+opacity*.53+')')
      glow.addColorStop(1,'#7500ff00')
      ctx.fillStyle=glow
      ctx.fillRect(x-step*30,y-step*30,step*60,step*60)
      dot(x,y,step*2.7,opacity,true)
    }
  }
  ctx.globalCompositeOperation='source-over'
}
function shards(t,mix,opacity){
  const c=center()
  for(let i=0;i<440;i++){
    const u=rand(i)
    const v=rand(i*2+9)
    const side=i%2===0?1:-1
    const f=smooth((mix-rand(i+61)*.36)/.64)
    const row=i%3
    const x= row===2 ? .035+.19*u : .16+u*(row===0?.79:.69)-v*.12
    const y= row===2 ? .18+v*.74-x*.37 : .015+.37*row+v*.19
    const destX=c.x+size*(x-.44), destY=c.y+size*(y-.5)
    const startX=c.x+side*(.14+rand(i*7)*.41)*width
    const startY=yAt(i*.13,t,u,side)
    dot((1-f)*startX+f*destX,(1-f)*startY+f*destY,Math.max(.5,size*(.0011+v*.0029)),opacity*(.28+u*.72),i%3===0)
  }
}
function draw(now){
  if(closing)return
  const elapsed=(now-start)/1000
  if (minimal || skipped) {
    document.body.classList.add('minimal')
    canvas.style.display='none'
    logo.style.opacity='1'
    logo.style.transform='translate('+(width*.5-size*.2)+'px,'+(height*.25)+'px) scale(.45)'
    title.style.opacity='1'
    if(ready && (!replay || skipped || elapsed>1.5)) finish()
    else if(replay) frame=requestAnimationFrame(draw)
    return
  }
  if(now-last<15){frame=requestAnimationFrame(draw);return}
  last=now
  // A fast start compresses only the remaining reveal. Never speed up the
  // actual flight, and never wait for the full replay before opening the UI.
  const remaining=ready && !replay ? Math.max(0,3-(readyAt-start)/1000) : 0
  const reveal=Math.min(.42,remaining*.5)
  const t=elapsed+(reveal?(remaining-reveal)*smooth((now-readyAt)/1000/reveal):0)
  const end=ready ? ease(clamp((t-Math.max(3,(readyAt-start)/1000))/.5)) : 0
  const c=center()
  const to=target || {x:Math.min(width*.02,33),y:height*.04,width:42,height:47}
  const fade=(1-end)
  const glow=smooth(t/.48)
  // The flowing background moves much more slowly than the DOM logo.
  // Use a lower refresh rate for it, especially on software-rendered desktops.
  if(now-lastPaint>=30){
    lastPaint=now
    paint(t,c,glow)
  }
  const f=smooth((t-1.57)/.9)
  const x=c.x-size*(320/720)
  const y=c.y-size*.5
  const scale=1-.12*(1-f)
  logo.style.opacity=String(f)
  logo.style.transform='translate('+(x*fade+to.x*end)+'px,'+(y*fade+to.y*end)+'px) scale('+(scale*fade+to.height/size*end)+')'
  logo.style.clipPath=f>.99?'none':'inset(-32% '+(99*(1-f))+'% -32% -30%)'
  title.style.opacity=String(fade*smooth((t-2.33)/.5))
  title.style.transform='translateY('+((1-smooth((t-2.33)/.55))*15)+'px)'
  document.body.style.backgroundColor='rgba(1,1,5,'+fade+')'
  canvas.style.opacity=String(fade)
  status.style.opacity=String(fade*glow)
  button.style.opacity=String(fade)
  if(end>=1)finish()
  else if(t>5 && !ready) retry=setTimeout(()=>{if(!closing)frame=requestAnimationFrame(draw)},65)
  else frame=requestAnimationFrame(draw)
}
function paint(t,c,glow) {
  ctx.clearRect(0,0,width,height)
  const light=ctx.createRadialGradient(c.x,c.y,0,c.x,c.y,width*.44)
  light.addColorStop(0,'rgba(97,22,187,'+glow*.21+')')
  light.addColorStop(.55,'rgba(37,6,66,'+glow*.09+')')
  light.addColorStop(1,'#00000000')
  ctx.fillStyle=light
  ctx.fillRect(0,0,width,height)
  if(t>.4)network(t,smooth((t-.4)/1.04))
  if(t>1.03 && t<2.8)shards(t,(t-1.2)/1.23,smooth((t-1.03)/.58)*(1-smooth((t-2.08)/.72)))
  if(t>1.92){
    const shine=smooth((t-1.92)/.7)*(1-.5*smooth(t-3.1))
    for(let n=0;n<310;n++){
      const layer=n%2
      const u=rand(n*7),v=rand(n+75)
      const drift=(t*.28+rand(n+2))%1
      const dx=(.438-.116*layer+.21*u*drift-.2*v)
      const dy=-.47+.37*layer+.18*v+.14*(rand(n*19)-.5)*drift
      dot(c.x+dx*size,c.y+dy*size,Math.max(.5,size*(.0012+rand(n*15)*.002)),
        shine*(1-drift)*(.42+.47*rand(n*16)),n%4===0)
    }
  }
}
function finish(){
  if(closing)return
  closing=true
  clearTimeout(retry)
  cancelAnimationFrame(frame)
  window.startup.finished()
}
function skip(){
  skipped=true
  window.startup.skip()
  if(ready)finish()
  else draw(performance.now())
}
fit()
window.addEventListener('resize',()=>{fit();if(minimal||skipped)draw(performance.now())})
window.addEventListener('keydown',e=>{if(['Escape','Enter',' '].includes(e.key))skip()})
window.addEventListener('pointerdown',skip)
button.addEventListener('click',skip)
window.startup.listen(data=>{
  const en=data.language==='en'
  document.documentElement.lang=en?'en':'ru'
  progress.setAttribute('aria-label',en?'Loading':'Загрузка')
  button.firstChild.nodeValue=en?'Skip ':'Пропустить '
  caption.textContent=(en?
    ['Opening studio','Starting local service','Connecting to the library','Loading modules','Ready']:
    ['Открываем студию','Запуск локального сервиса','Подключение библиотеки','Загрузка модулей','Готово'])[data.step]
  progress.value=data.step
  minimal=minimal || data.reduced
  replay=Boolean(data.replay)
  if(!start)start=performance.now()
  if(data.step===4 && !ready){
    ready=true
    readyAt=performance.now()
    target=data.logo
  }
  clearTimeout(retry)
  cancelAnimationFrame(frame)
  frame=requestAnimationFrame(draw)
})
