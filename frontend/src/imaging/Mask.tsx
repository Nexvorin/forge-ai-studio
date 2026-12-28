import { useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'
import { Brush, Eraser, Redo2, Undo2, X } from 'lucide-react'
import { useQuery, type Dict } from '../studio'
import { Button, Field, Loading, Notice, PathInput } from '../ui'
import type { Stroke } from './flow'

function paint(canvas:HTMLCanvasElement, strokes:Stroke[]) {
  const ctx=canvas.getContext('2d')
  if(!ctx)return
  const w=canvas.width, h=canvas.height
  ctx.clearRect(0,0,w,h)
  ctx.strokeStyle='#e49aff'
  ctx.lineCap='round'
  ctx.lineJoin='round'
  for(const stroke of strokes) {
    ctx.globalCompositeOperation=stroke.erase?'destination-out':'source-over'
    ctx.lineWidth=Math.max(1,stroke.size*Math.min(w,h))
    ctx.beginPath()
    const [x,y]=stroke.points[0]
    ctx.moveTo(x*w,y*h)
    for(const [px,py] of stroke.points)ctx.lineTo(px*w,py*h)
    if(stroke.points.length===1)ctx.lineTo(x*w+.01,y*h)
    ctx.stroke()
  }
}

function Mask({image, width,height, strokes, update}: {
  image:string, width:number, height:number, strokes:Stroke[], update:(value:Stroke[])=>void,
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const sizeHint = useId()
  const draft = useRef<Stroke|null>(null)
  const [radius,size] = useState(.12)
  const [erase,eraser] = useState(false)
  const [future,redo] = useState<Stroke[]>([])
  const [cursor,at] = useState<[number,number]>([.5,.5])
  const [keyboard,show] = useState(false)
  const total = strokes.reduce((v,s)=>v+s.points.length,0)
  useEffect(()=>{ if(ref.current)paint(ref.current,strokes) },[strokes,width,height])
  function position(e:PointerEvent<HTMLCanvasElement>):[number,number] {
    const rect=e.currentTarget.getBoundingClientRect()
    const bound=(n:number)=>Math.max(0,Math.min(1,Math.round(n*10000)/10000))
    return [bound((e.clientX-rect.left)/rect.width),bound((e.clientY-rect.top)/rect.height)]
  }
  function finish() {
    if(!draft.current)return
    update([...strokes,draft.current])
    draft.current=null
    redo([])
  }
  const full=strokes.length>=256 || total>=16384
  function key(e:KeyboardEvent<HTMLCanvasElement>) {
    if(e.key===' ' || e.key==='Enter') {
      e.preventDefault()
      if(!full) {update([...strokes,{size:radius,erase,points:[cursor]}]);redo([])}
      return
    }
    const direction:Record<string,[number,number]>={ArrowRight:[1,0],ArrowLeft:[-1,0],ArrowDown:[0,1],ArrowUp:[0,-1]}
    if(!direction[e.key])return
    e.preventDefault()
    show(true)
    const [dx,dy]=direction[e.key]
    const axis=(v:number, change:number)=>Math.max(0,Math.min(1,v+change*(e.shiftKey ? .1 : .02)))
    at(([x,y])=>[axis(x,dx),axis(y,dy)])
  }
  return <div className="stack tight">
    <div className="im-mask" style={{aspectRatio:width+'/'+height, width:'min(100%,'+(350*width/height)+'px)'}}>
      <img src={image} alt="Исходник для замены области"/>
      <canvas ref={ref} width={width} height={height} tabIndex={0} role="application"
        aria-label="Маска. Стрелки перемещают кисть, пробел рисует."
        onFocus={()=>show(true)} onBlur={()=>show(false)} onKeyDown={key}
        onPointerDown={e=>{
          if(full || e.button!==0 || !e.isPrimary || draft.current)return
          show(false)
          e.currentTarget.setPointerCapture(e.pointerId)
          draft.current={size:radius,erase,points:[position(e)]}
          paint(e.currentTarget,[...strokes,draft.current])
        }}
        onPointerMove={e=>{
          if(!draft.current || !e.isPrimary || total+draft.current.points.length>=16384)return
          const point=position(e)
          const prev=draft.current.points.at(-1)!
          if(Math.hypot(prev[0]-point[0],prev[1]-point[1])<.002)return
          draft.current.points.push(point)
          paint(e.currentTarget,[...strokes,draft.current])
        }} onPointerUp={finish} onLostPointerCapture={finish}/>
      {keyboard && <i style={{left:cursor[0]*100+'%',top:cursor[1]*100+'%',
        width:radius*100*Math.min(width,height)/width+'%'}}/>}
    </div>
    <div className="row">
      <Button icon={Brush} title="Кисть" aria-pressed={!erase} onClick={()=>eraser(false)}/>
      <Button icon={Eraser} title="Ластик" aria-pressed={erase} onClick={()=>eraser(true)}/>
      <Button icon={Undo2} title="Отменить штрих" disabled={!strokes.length} onClick={()=>{
        redo([...future,strokes.at(-1)!]);update(strokes.slice(0,-1))
      }}/>
      <Button icon={Redo2} title="Повторить штрих" disabled={!future.length} onClick={()=>{
        update([...strokes,future.at(-1)!]);redo(future.slice(0,-1))
      }}/>
      <Button icon={X} title="Очистить маску" disabled={!strokes.length} onClick={()=>{update([]);redo([])}}/>
      <label className="im-brush-size"> <span>{Math.round(radius*100)}%</span>
        <input aria-label="Размер кисти" aria-describedby={sizeHint} aria-valuetext={Math.round(radius*100)+'%'}
          type="range" min={.01} max={.7} step={.01} value={radius} onChange={e=>size(e.target.valueAsNumber)}/>
      </label>
    </div>
    <small id={sizeHint}>Диаметр кисти задан в процентах от короткой стороны. Ластик снимает выделение.</small>
    <small>Закрасьте область замены. Кисть можно перемещать стрелками и рисовать пробелом. Пиксели вне маски сохранятся.</small>
    {full && <Notice tone="warn">Достигнут предел штрихов. Упростите маску или выберите кисть крупнее.</Notice>}
  </div>
}

export default function SourceEditor({options,patch}:{options:Dict,patch:(value:Dict)=>void}) {
  const {source,width,height,mode,mask}=options
  const ready = source && (source.path || source.item) && Number.isInteger(width) && width>=8 && width<=16384 &&
    Number.isInteger(height) && height>=8 && height<=16384 && width*height<=24000000
  const data = useQuery<Dict>('imaging_source',ready ? {source,width,height}:null,0,350)
  return <>
    <PathInput label="Исходное изображение" value={source?.path||''}
      placeholder={source?.item?'Из локальной галереи':'JPEG, PNG, BMP, GIF, WebP'}
      onChange={path=>patch({source:path ? {path}:null, mask:[]})}/>
    {data.error && <Notice tone="error">{data.error}</Notice>}
    {data.loading && <Loading/>}
    {data.data && (mode==='inpaint' ?
      <Mask key={JSON.stringify(source)} image={data.data.image} width={width} height={height}
        strokes={mask} update={mask=>patch({mask})}/> :
      <img className="im-source" src={data.data.image} alt="Исходное изображение"/>)}
    <Field label={'Сила изменения · '+Math.round(options.strength*100)+'%'}
      hint="Чем больше значение, тем сильнее модель меняет исходник. В галерее останется кадрированная копия для сравнения и повторного запуска.">
      <input type="range" min={.01} max={1} step={.01} value={options.strength}
        aria-valuetext={Math.round(options.strength*100)+'%'} onChange={e=>patch({strength:e.target.valueAsNumber})}/>
    </Field>
  </>
}
