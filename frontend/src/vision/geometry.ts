import { paint } from './Visuals'

export type Point=[number,number]
export type VectorShape={kind:'box'|'polygon',points:Point[],label:number}
export type Mask={kind:'mask',runs:number[],width:number,height:number,label:number}
export type Shape=VectorShape|Mask

export const clamp=(n:number,min=0,max=1)=>Math.min(max,Math.max(min,n))
export const rectangle=(a:Point,b:Point):Point[]=>[
  [Math.min(a[0],b[0]),Math.min(a[1],b[1])],[Math.max(a[0],b[0]),Math.max(a[1],b[1])],
]
export function move(shape:VectorShape,delta:Point):VectorShape{
  const x=shape.points.map(p=>p[0]),y=shape.points.map(p=>p[1])
  const dx=clamp(delta[0],-Math.min(...x),1-Math.max(...x))
  const dy=clamp(delta[1],-Math.min(...y),1-Math.max(...y))
  return {...shape,points:shape.points.map(([u,v])=>[u+dx,v+dy])}
}

function canvas(width:number,height:number){
  const element=document.createElement('canvas')
  element.width=width
  element.height=height
  return element.getContext('2d',{willReadFrequently:true})!
}

function decode(mask:Mask){
  const ctx=canvas(mask.width,mask.height)
  const px=ctx.createImageData(mask.width,mask.height)
  const color=paint(mask.label).slice(1)
  const values=[0,2,4].map(n=>parseInt(color.slice(n,n+2),16))
  const {runs}=mask
  for(let i=0;i<runs.length;i+=2){
    for(let n=runs[i]*4;n<4*(runs[i]+runs[i+1]);n+=4){
      px.data[n]=values[0]
      px.data[n+1]=values[1]
      px.data[n+2]=values[2]
      px.data[n+3]=255
    }
  }
  ctx.putImageData(px,0,0)
  return ctx
}

const urls=new WeakMap<Mask,string>()
export function maskURL(shape:Mask){
  if(!urls.has(shape))urls.set(shape,decode(shape).canvas.toDataURL('image/png'))
  return urls.get(shape)!
}

export function paintMask(path:Point[],radius:number,label:number,width:number,height:number,erase:boolean,base?:Mask):Mask|null{
  const factor=Math.min(1,1024/Math.max(width,height))
  const ctx=base?decode(base):canvas(Math.max(1,Math.round(width*factor)),Math.max(1,Math.round(height*factor)))
  const w=ctx.canvas.width,h=ctx.canvas.height,r=radius*w/width
  ctx.globalCompositeOperation=erase?'destination-out':'source-over'
  ctx.lineWidth=r*2
  ctx.lineCap=ctx.lineJoin='round'
  ctx.strokeStyle=ctx.fillStyle=paint(label)
  ctx.beginPath()
  ctx.moveTo(path[0][0]*w,path[0][1]*h)
  if(path.length===1){
    ctx.arc(path[0][0]*w,path[0][1]*h,r,0,Math.PI*2)
    ctx.fill()
  } else {
    for(const [x,y] of path.slice(1))ctx.lineTo(x*w,y*h)
    ctx.stroke()
  }
  const pixels=ctx.getImageData(0,0,w,h).data,runs:number[]=[]
  let start=-1
  for(let i=0;i<=w*h;i++){
    const on=i<w*h&&pixels[4*i+3]>127
    if(on&&start<0)start=i
    if(!on&&start>=0){runs.push(start,i-start);start=-1}
  }
  return runs.length?{kind:'mask',width:w,height:h,label,runs}:null
}
