import { useEffect, useRef, useState, type PointerEvent } from 'react'
import {
  Brush, Check, ChevronLeft, ChevronRight, Eraser, Hand, Maximize, MousePointer2, Pentagon,
  Plus, Redo2, RectangleHorizontal, Save, Trash2, Undo2, ZoomIn, ZoomOut,
} from 'lucide-react'
import { api, num, useAction, useQuery, useStudio, type Dict, type Item } from '../studio'
import { Button, Loading, Modal, Notice } from '../ui'
import { clamp, maskURL, move, paintMask, rectangle, type Mask, type Point, type Shape, type VectorShape } from './geometry'
import { paint, splitNames } from './Visuals'

type Tool='select'|'pan'|'box'|'polygon'|'brush'|'eraser'
type Document={classes:string[],label:number|null,annotations:Shape[]}
type EditorData={row:{name:string,width:number,height:number,split:string,annotations:Shape[],label:number|null,reviewed:boolean},image:string,meta:Dict}
type Gesture={tool:Tool,start:Point,at:Point,pan:Point,target:number,vertex:number,path:Point[]}
type Props={item:Item,initial:number,close:(last:number)=>void}
const modes:[Tool,typeof Hand,string][]=[
  ['select',MousePointer2,'Выбрать или переместить · V'],['pan',Hand,'Перемещение холста · Пробел'],
  ['box',RectangleHorizontal,'Рамка · B'],['polygon',Pentagon,'Полигон · P'],['brush',Brush,'Кисть · M'],['eraser',Eraser,'Ластик · E'],
]
const shortcut:Record<string,Tool>={KeyV:'select',KeyB:'box',KeyP:'polygon',KeyM:'brush',KeyE:'eraser'}

function editorState(data:EditorData):Document{
  return {classes:data.meta.classes,label:data.row.label,annotations:data.row.annotations}
}

export default function Editor({item,initial,close}:Props){
  const [index,show]=useState(initial)
  const {data,error}=useQuery<EditorData>('vision_row',{id:item.id,index,size:1440})
  if(!data)return <Modal title="Разметка" onClose={()=>close(index)}>
    {error?<Notice tone="error">{error}</Notice>:<Loading/>}
  </Modal>
  return <Drawing key={index} data={data} item={item} index={index} navigate={to=>to<0?close(index):show(to)}/>
}

function Drawing({data,item,index,navigate}:{data:EditorData,item:Item,index:number,navigate:(i:number)=>void}){
  const {toast,refresh}=useStudio()
  const {run,busy,error}=useAction()
  const {row:{width:w,height:h,name,split},meta}=data
  const cls=meta.task==='classification'
  const [revision,setRevision]=useState<string>(meta.revision)
  const [stack,setStack]=useState<Document[]>(()=>[editorState(data)])
  const [cursor,at]=useState(0)
  const [saved,setSaved]=useState(stack[0])
  const [reviewed,markReviewed]=useState(data.row.reviewed)
  const doc=stack[cursor]
  const dirty=doc!==saved
  const [label,pick]=useState(doc.label??0)
  // For a classifier the highlighted class is part of the undoable document.
  const currentLabel=cls ? doc.label??0 : Math.min(label,doc.classes.length-1)
  const [selected,select]=useState(-1)
  const [tool,setTool]=useState<Tool>(cls?'pan':meta.task==='segmentation'?'brush':'box')
  const [size,brush]=useState(2)
  const [zoom,setZoom]=useState(1)
  const [pan,setPan]=useState<Point>([0,0])
  const [draft,setDraft]=useState<Point[]>([])
  const [hover,setHover]=useState<Point>()
  const [gesture,drag]=useState<Gesture>()
  const [confirm,ask]=useState<number>()
  const [newClass,adding]=useState('')
  const [editing,rename]=useState<number>()
  const [remove,setRemove]=useState(false)
  const svg=useRef<SVGSVGElement>(null)
  const space=useRef(false)
  const active=doc.annotations[selected]
  const radius=Math.max(w,h)*size/100
  const dot=Math.max(w,h)*.009/zoom
  const color=paint(currentLabel)
  const validClasses=doc.classes.every(s=>s.trim()&&s.trim().length<=80)&&
    new Set(doc.classes.map(s=>s.trim().toLowerCase())).size===doc.classes.length
  const needsObject=meta.tutorial&&index===0&&!doc.annotations.length
  const canSave=validClasses&&!draft.length&&!gesture&&!busy&&!needsObject&&(dirty||!reviewed)
  const coords=(points:Point[])=>points.map(([x,y])=>[x*w,y*h].join(',')).join(' ')
  function reset(){
    setZoom(1); setPan([0,0])
  }
  function changeZoom(n:number){
    const value=clamp(n,.5,8)
    if(value<=1)setPan([0,0])
    setZoom(value)
  }
  function commit(changes:Partial<Document>){
    const next=[...stack.slice(0,cursor+1),{...doc,...changes}].slice(-50)
    setStack(next); at(next.length-1)
  }
  function undo(target:number){
    if(draft.length){setDraft(draft.slice(0,-1));return}
    at(clamp(target,0,stack.length-1));select(-1);rename(undefined);drag(undefined)
  }
  function selectTool(value:Tool){
    setTool(value);drag(undefined);setDraft([]);setHover(undefined)
    if(value!=='select')select(-1)
  }
  function choose(label:number){
    if(cls){
      if(label!==doc.label)commit({label})
      return
    }
    pick(label)
    if(tool==='select'&&active&&label!==active.label)replace(selected,{...active,label})
  }
  function replace(i:number,shape:Shape|null){
    const annotations=doc.annotations.slice()
    if(shape){
      if(i===-1)annotations.push(shape)
      else annotations[i]=shape
      select(i===-1?annotations.length-1:i)
    }else if(i>=0){
      annotations.splice(i,1)
      select(-1)
    }else return
    commit({annotations})
    if(shape&&i===-1)window.dispatchEvent(new CustomEvent('forge-learn',{detail:'vision-drawn'}))
  }
  function leave(to:number){
    if(draft.length){setDraft([]);return}
    if(dirty)ask(to)
    else navigate(to)
  }
  function save(to?:number){
    if(!canSave)return
    run(async()=>{
      const reply=await api('vision_save',{dataset:item.id,index,revision,...doc})
      setRevision(reply.meta.revision)
      const next={...doc,classes:reply.meta.classes}
      setSaved(next)
      markReviewed(true)
      setStack([next]);at(0);ask(undefined);rename(undefined)
      toast('Разметка сохранена')
      window.dispatchEvent(new CustomEvent('forge-learn',{detail:'vision-saved'}))
      await refresh()
      if(to!==undefined)navigate(to)
    })
  }
  function point(e:PointerEvent<SVGSVGElement>,inside=false):Point|null{
    const matrix=e.currentTarget.getScreenCTM()
    if(!matrix)return null
    const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(matrix.inverse())
    if(inside&&(p.x<0||p.y<0||p.x>w||p.y>h))return null
    return [clamp(p.x/w),clamp(p.y/h)]
  }
  function finishPolygon(){
    if(draft.length<3)return
    replace(-1,{kind:'polygon',label:currentLabel,points:draft})
    setDraft([])
  }
  function start(e:PointerEvent<SVGSVGElement>){
    if(busy||e.button>1)return
    e.preventDefault()
    // Pointer capture suppresses the browser's normal focus change. Return
    // keyboard shortcuts to the stage after editing a class or brush size.
    e.currentTarget.focus({preventScroll:true})
    const mode:Tool=space.current||e.button===1?'pan':tool
    const p=point(e,mode!=='pan')
    if(!p)return
    if(mode==='polygon'){
      const last=draft.at(-1)
      if(draft.length>=3&&Math.hypot((draft[0][0]-p[0])*w,(draft[0][1]-p[1])*h)<2.5*dot){finishPolygon();return}
      if(last&&Math.hypot((last[0]-p[0])*w,(last[1]-p[1])*h)<.5*dot)return
      if(draft.length<4096)setDraft([...draft,p])
      return
    }
    const hit=(e.target as SVGElement).closest('[data-object]')
    const target=Number(hit?.getAttribute('data-object')??-1)
    const vertex=Number(hit?.getAttribute('data-vertex')??-1)
    if(mode==='select'){
      select(target)
      if(target<0)return
      pick(doc.annotations[target].label)
      if(doc.annotations[target].kind==='mask')return
    }
    e.currentTarget.setPointerCapture(e.pointerId)
    drag({tool:mode,start:mode==='pan'?[e.clientX,e.clientY]:p,at:p,pan,target,vertex,path:[p]})
  }
  function update(e:PointerEvent<SVGSVGElement>){
    const p=point(e)
    if(!p)return
    if(tool==='brush'||tool==='eraser'||tool==='polygon')setHover(p)
    if(!gesture)return
    if(gesture.tool==='pan'){
      setPan([gesture.pan[0]+e.clientX-gesture.start[0],gesture.pan[1]+e.clientY-gesture.start[1]])
      return
    }
    const stroke=gesture.tool==='brush'||gesture.tool==='eraser'
    drag({...gesture,at:p,path:stroke&&gesture.path.length<10000?[...gesture.path,p]:gesture.path})
  }
  function changed(g:Gesture):VectorShape|null{
    if(g.tool==='box')return {kind:'box',label:currentLabel,points:rectangle(g.start,g.at)}
    const shape=doc.annotations[g.target]
    if(g.tool!=='select'||!shape||shape.kind==='mask')return null
    if(g.vertex>=0){
      const points=shape.points.slice()
      points[g.vertex]=g.at
      return {...shape,points:shape.kind==='box'?rectangle(points[0],points[1]):points}
    }
    return move(shape,[g.at[0]-g.start[0],g.at[1]-g.start[1]])
  }
  function finish(e:PointerEvent<SVGSVGElement>){
    if(!gesture)return
    drag(undefined)
    const p=point(e)??gesture.at
    if(gesture.tool==='pan')return
    const shape=changed({...gesture,at:p})
    if(shape){
      if(shape.kind==='box'&&(shape.points[0][0]===shape.points[1][0]||shape.points[0][1]===shape.points[1][1]))return
      if(gesture.start[0]===p[0]&&gesture.start[1]===p[1])return
      replace(gesture.tool==='box'?-1:gesture.target,shape)
    }else if(gesture.tool==='brush'||gesture.tool==='eraser'){
      const i=doc.annotations.findLastIndex(a=>a.kind==='mask'&&a.label===currentLabel)
      if(gesture.tool==='eraser'&&i<0)return
      const mask=paintMask(gesture.path,radius,currentLabel,w,h,gesture.tool==='eraser',doc.annotations[i] as Mask|undefined)
      replace(i,mask)
    }
  }
  useEffect(()=>{
    function keydown(e:KeyboardEvent){
      if(confirm!==undefined||remove||busy||e.target instanceof HTMLInputElement||e.target instanceof HTMLTextAreaElement)return
      const command=e.ctrlKey||e.metaKey
      if(command&&e.code==='KeyS')save()
      else if(command&&e.code==='KeyZ')undo(cursor+(e.shiftKey?1:-1))
      else if(command&&e.code==='KeyY')undo(cursor+1)
      else if(command||e.altKey)return
      else if(e.code==='Space'&&!(e.target instanceof HTMLButtonElement))space.current=true
      else if(e.code==='Enter'&&draft.length>=3)finishPolygon()
      else if(e.code==='Delete'&&selected>=0)replace(selected,null)
      else if(e.code==='ArrowLeft'&&index>0)leave(index-1)
      else if(e.code==='ArrowRight'&&index+1<meta.count)leave(index+1)
      else if(e.code==='Equal'||e.code==='NumpadAdd')changeZoom(zoom*1.25)
      else if(e.code==='Minus'||e.code==='NumpadSubtract')changeZoom(zoom/1.25)
      else if(e.code==='Digit0')reset()
      else if(/^Digit[1-9]$/.test(e.code)&&Number(e.code[5])<=doc.classes.length)choose(Number(e.code[5])-1)
      else if(!cls&&shortcut[e.code])selectTool(shortcut[e.code])
      else return
      e.preventDefault();e.stopPropagation()
    }
    function keyup(e:KeyboardEvent){if(e.code==='Space')space.current=false}
    function blur(){space.current=false}
    window.addEventListener('keydown',keydown,true)
    window.addEventListener('keyup',keyup)
    window.addEventListener('blur',blur)
    return ()=>{
      window.removeEventListener('keydown',keydown,true);window.removeEventListener('keyup',keyup);window.removeEventListener('blur',blur)
    }
  })
  useEffect(()=>{
    const target=svg.current
    if(!target)return
    const wheel=(e:WheelEvent)=>{e.preventDefault();changeZoom(zoom*(e.deltaY>0?.87:1.15))}
    target.addEventListener('wheel',wheel,{passive:false})
    return ()=>target.removeEventListener('wheel',wheel)
  },[zoom])
  const provisional=gesture?changed(gesture):null
  function vector(shape:VectorShape){
    const [a,b]=shape.points
    return shape.kind==='box'?<rect x={a[0]*w} y={a[1]*h} width={(b[0]-a[0])*w} height={(b[1]-a[1])*h}
      vectorEffect="non-scaling-stroke"/>:<polygon points={coords(shape.points)} vectorEffect="non-scaling-stroke"/>
  }
  return <Modal title={<>{cls?'Классы изображений':'Разметка объектов'} · {index+1} / {meta.count}</>}
    className="v-editor" onClose={()=>!busy&&leave(-1)}
    actions={<>
      <Button icon={ChevronLeft} title="Предыдущий кадр" onClick={()=>leave(index-1)} disabled={index===0||busy}/>
      <Button icon={ChevronRight} title="Следующий кадр" onClick={()=>leave(index+1)} disabled={index+1>=meta.count||busy}/>
      <span className="muted small">{splitNames[split]} · {w} × {h}{dirty?' · Есть изменения':''}</span>
      <Button icon={Save} variant="primary" data-learn="vision-save" busy={busy} disabled={!canSave} onClick={()=>save()}>Сохранить</Button>
      <Button icon={Check} className="v-next" title="Сохранить и далее" aria-label="Сохранить и далее"
        disabled={!canSave} onClick={()=>save(index+1<meta.count?index+1:-1)}><span>Сохранить и далее</span></Button>
    </>}>
    <div className="v-editor-grid">
      <section className="stack tight">
        <div className="row v-tools" role="group" aria-label="Инструменты разметки">
          {modes.filter(([id])=>!cls||id==='pan').map(([id,Icon,label])=><Button key={id} icon={Icon}
            variant={tool===id?'primary':'ghost'} title={label} aria-pressed={tool===id}
            data-learn={id==='box'?'vision-draw':undefined} onClick={()=>selectTool(id)}/>)}
          <Button icon={Undo2} variant="ghost" title="Отменить · Ctrl+Z" disabled={!cursor&&!draft.length} onClick={()=>undo(cursor-1)}/>
          <Button icon={Redo2} variant="ghost" title="Повторить · Ctrl+Y" disabled={cursor===stack.length-1||!!draft.length} onClick={()=>undo(cursor+1)}/>
          <Button icon={ZoomOut} variant="ghost" title="Уменьшить" onClick={()=>changeZoom(zoom/1.25)}/>
          <small>{num(zoom*100)}%</small>
          <Button icon={ZoomIn} variant="ghost" title="Увеличить" onClick={()=>changeZoom(zoom*1.25)}/>
          <Button icon={Maximize} variant="ghost" title="Вписать в окно · 0" onClick={reset}/>
        </div>
        <div className={'v-stage tool-'+tool}>
          <svg ref={svg} data-focus tabIndex={0} role="img" aria-label={name} viewBox={'0 0 '+w+' '+h}
            style={{transform:'translate('+pan[0]+'px,'+pan[1]+'px) scale('+zoom+')'}}
            onPointerDown={start} onPointerMove={update} onPointerUp={finish} onPointerCancel={()=>drag(undefined)}
            onPointerLeave={()=>setHover(undefined)} onDoubleClick={()=>tool==='polygon'&&finishPolygon()}>
            <image href={data.image} width={w} height={h}/>
            {doc.annotations.map((original,i)=>{
              const shape=provisional&&gesture?.tool==='select'&&gesture.target===i?provisional:original
              const isActive=selected===i
              return <g key={i} data-object={i} stroke={paint(shape.label)} fill={paint(shape.label)}
                strokeWidth={isActive?3:2} fillOpacity={isActive?.27:.1}>
                {shape.kind==='mask'?<image href={maskURL(shape)} opacity={isActive?.76:.6} width={w} height={h}
                  pointerEvents="none" preserveAspectRatio="none"/>:vector(shape)}
                {isActive && tool==='select'&&shape.kind!=='mask'&&shape.points.map(([x,y],j)=>
                  <circle key={j} data-object={i} data-vertex={j} cx={x*w} cy={y*h} r={dot} fillOpacity="1"
                    fill="#fff" vectorEffect="non-scaling-stroke"/>)}
              </g>
            })}
            {provisional&&gesture?.tool==='box'&&<g stroke={color} fill={color} fillOpacity=".14" strokeWidth="2">{vector(provisional)}</g>}
            {!!draft.length&&<g stroke={color} fill={color}>
              <polyline points={coords(hover?[...draft,hover]:draft)} strokeWidth="2" fillOpacity=".14" vectorEffect="non-scaling-stroke"/>
              {draft.map(([x,y],i)=><circle key={i} cx={x*w} cy={y*h} r={i?dot:dot*1.5}/>)}
            </g>}
            {gesture&&(gesture.tool==='brush'||gesture.tool==='eraser')&&<polyline points={coords(gesture.path)}
              stroke={tool==='eraser'?'white':color} strokeLinecap="round" strokeLinejoin="round" strokeWidth={radius*2} opacity=".7" fill="none"/>}
            {hover&&(tool==='brush'||tool==='eraser')&&<circle cx={hover[0]*w} cy={hover[1]*h} r={radius}
              stroke="white" fill={tool==='brush'?color:'white'} fillOpacity=".4" pointerEvents="none" vectorEffect="non-scaling-stroke"/>}
          </svg>
        </div>
        <div className="split">
          <small className="truncate" title={name}>{name}</small>
          {tool==='polygon'&&<Button disabled={draft.length<3} onClick={finishPolygon}>Замкнуть полигон · Enter</Button>}
          {(tool==='brush'||tool==='eraser')&&<label className="row v-brush">Радиус кисти
            <input type="range" min=".25" max="10" step=".25" value={size} onChange={e=>brush(e.target.valueAsNumber)}/>
            {num(radius)} px
          </label>}
        </div>
        <small>{cls?'Назначьте класс из списка. Стрелки переключают фотографии.':
          tool==='polygon'?'Поставьте не менее трёх точек и нажмите Enter. Esc отменяет контур.':
          tool==='brush'?'Рисуйте маску выбранного класса. Ластик стирает только этот слой.':
          tool==='eraser'?'Стирайте кистью маску выбранного класса. Для рамок и полигонов используйте Delete.':
          tool==='select'?'Выберите фигуру. Перетащите её целиком или потяните за белую точку.':
          tool==='box'?'Протяните рамку между противоположными углами объекта.':
          'Перетащите холст или измените масштаб колёсиком. Клавиша 0 возвращает исходный вид.'}</small>
        {(error||!validClasses) && <Notice tone="error">{error||'Названия классов должны быть непустыми и разными.'}</Notice>}
      </section>
      <aside className="stack v-editor-aside">
        <div className="stack tight">
          <h3>Классы</h3>
          <div className="v-labels">
            {doc.classes.map((text,i)=><div key={i} className="row">
              {editing===i?<input autoFocus aria-label="Новое имя класса" maxLength={80} value={text}
                onChange={e=>commit({classes:doc.classes.map((v,j)=>j===i?e.target.value:v)})}
                onBlur={()=>rename(undefined)} onKeyDown={e=>{if(e.key==='Enter')rename(undefined)}}/>:
                <button type="button" className="v-chip" aria-pressed={currentLabel===i} onClick={()=>choose(i)}>
                  <i style={{background:paint(i)}}/>{text}{i<9&&<kbd>{i+1}</kbd>}
                </button>}
              <Button variant="ghost" className="slim" title="Переименовать" onClick={()=>rename(i)}>Aa</Button>
              {i>0&&i===doc.classes.length-1&&<Button icon={Trash2} variant="ghost" className="slim" title="Удалить класс" onClick={()=>setRemove(true)}/>}
            </div>)}
          </div>
          <form className="row v-add-class" onSubmit={e=>{
            e.preventDefault()
            if(!newClass.trim()||doc.classes.length>=128)return
            commit({classes:[...doc.classes,newClass.trim()]});adding('')
          }}>
            <input value={newClass} aria-label="Новый класс" placeholder="Новый класс" maxLength={80} onChange={e=>adding(e.target.value)}/>
            <Button icon={Plus} type="submit" title="Добавить класс" disabled={!newClass.trim()||doc.classes.length>=128}/>
          </form>
        </div>
        {!cls && <section className="stack tight">
          <h3>Объекты · {doc.annotations.length}</h3>
          <div className="v-labels">
            {doc.annotations.map(({kind,label},i)=><button type="button" key={i} className="v-chip"
              onClick={()=>{selectTool('select');select(i);pick(label)}} aria-pressed={selected===i}>
              <i style={{background:paint(label)}}/>{doc.classes[label]} · {kind==='box'?'Рамка':kind==='polygon'?'Полигон':'Маска'}
            </button>)}
          </div>
          {active&&<Button icon={Trash2} variant="danger" onClick={()=>replace(selected,null)}>Удалить объект</Button>}
        </section>}
        <small>1–9 · выбор класса<br/>Ctrl+S · сохранить<br/>Ctrl+Z / Ctrl+Y · отменить или повторить<br/>← / → · сменить кадр</small>
      </aside>
    </div>
    {confirm!==undefined&&<Modal title="Сохранить изменения?" onClose={()=>ask(undefined)} actions={<>
      <Button onClick={()=>ask(undefined)}>Отмена</Button>
      <Button variant="danger" onClick={()=>navigate(confirm)}>Не сохранять</Button>
      <Button variant="primary" disabled={!canSave} onClick={()=>save(confirm)}>Сохранить</Button>
    </>}><p>Несохранённые изменения разметки будут потеряны.</p>{error&&<Notice tone="error">{error}</Notice>}</Modal>}
    {remove&&<Modal title="Удалить последний класс?" onClose={()=>setRemove(false)} actions={<>
      <Button onClick={()=>setRemove(false)}>Отмена</Button>
      <Button variant="danger" onClick={()=>{
        const i=doc.classes.length-1
        if(doc.label===i||doc.annotations.some(a=>a.label===i))toast('Сначала назначьте другой класс объектам.','error')
        else commit({classes:doc.classes.slice(0,-1)})
        setRemove(false)
      }}>Удалить</Button>
    </>}><p>Можно удалить только класс, который не используется ни в одном кадре.</p></Modal>}
  </Modal>
}
