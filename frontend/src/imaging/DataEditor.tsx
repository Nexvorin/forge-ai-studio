import { useRef, useState, type PointerEvent } from 'react'
import { ArrowRight, Check, ChevronLeft, ChevronRight, Crop, Download, ImageOff, Layers, RotateCcw, Save, Tags } from 'lucide-react'
import { num, useQuery, type Dict, type Item } from '../studio'
import { Button, Field, Loading, Modal, Notice, NumberField, Panel, Toggle } from '../ui'
import { Thumbnail } from './Common'
import AutoCaption from './AutoCaption'
import type { Catalog, Context, Edit, Picture } from './flow'

const pageSize = 12
const issueLabel: Record<string,string> = {
  tiny:'Меньше 32 пикселей', aspect:'Узкий кадр', flat:'Мало деталей',
}
const parseTags = (input:string) => [...new Set(input.split(',').map(s=>s.trim()).filter(Boolean))]
const tagWarning = 'Оставьте до 24 тегов, каждый длиной до 48 знаков.'
const validTags = (tags:string[]) => tags.length<=24 && tags.every(t=>Array.from(t).length<=48)
const validCrop = (box:number[]) => box.every(v=>Number.isFinite(v) && 0<=v && v<=1) &&
  box[0]<box[2] && box[1]<box[3]
const validResize = (size:number[])=>size.every(v=>Number.isInteger(v) && v>=8 && v<=4096)
const invalidEdit = (edit:Edit) => edit.tags && !validTags(parseTags(edit.tags.join(','))) ||
  edit.crop && !validCrop(edit.crop) || edit.resize && !validResize(edit.resize)
// Keep crop edges in sync with Python round(), including half-pixel ties.
const pixel = (v:number)=>v%1===.5 && Math.floor(v)%2===0 ? Math.floor(v) : Math.round(v)
const clipSize=(box:number[],row:Picture)=>[
  pixel(box[2]*row.width)-pixel(box[0]*row.width),pixel(box[3]*row.height)-pixel(box[1]*row.height)
]

function CropEditor({id, row, change, personal, update}:{
  id:string,row:Picture,change:Edit,personal?:Edit,update:(value:Partial<Edit>)=>void
}) {
  const box = change.crop || [0,0,1,1]
  const drawing=useRef<{id:number,start:number[]}|null>(null)
  const [dragging,drag] = useState(false)
  function spot(e:PointerEvent<HTMLDivElement>) {
    const b = e.currentTarget.getBoundingClientRect()
    const clamp = (v:number)=> Math.max(0,Math.min(1,Math.round(v*1000)/1000))
    return [clamp((e.clientX-b.left)/b.width),clamp((e.clientY-b.top)/b.height)]
  }
  function move(e:PointerEvent<HTMLDivElement>) {
    if (drawing.current?.id!==e.pointerId) return
    const [x,y] = spot(e)
    const [l,t] = drawing.current.start
    if (Math.abs(l-x)>.01 && Math.abs(t-y)>.01) update({crop:[Math.min(x,l),Math.min(y,t),Math.max(x,l),Math.max(y,t)]})
  }
  function finish(e:PointerEvent<HTMLDivElement>) {
    if(drawing.current?.id!==e.pointerId)return
    drawing.current=null
    drag(false)
  }
  const clipped = clipSize(box,row)
  const goodCrop=validCrop(box) && clipped.every(n=>n>0)
  const resized = change.resize || clipped.map(n=>Math.max(8,Math.min(n,4096)))
  const transformed = !!(change.crop || change.resize)
  const checked = useQuery<Dict>('imaging_edit_preview',
    transformed && !dragging && goodCrop && validResize(resized) ?
      {id,change:{index:row.index,crop:change.crop,resize:change.resize,keep_ratio:change.keep_ratio}} : null,0,260)
  return <>
    <div className="im-crop-wrap">
      <div className="im-crop" style={{aspectRatio:row.width+'/'+row.height, width:'min(100%, '+(240*row.width/row.height)+'px)'}}
        onPointerDown={event=>{
          if(event.button!==0 || drawing.current) return
          event.preventDefault()
          event.currentTarget.setPointerCapture(event.pointerId)
          drawing.current={id:event.pointerId,start:spot(event)}
          drag(true)
        }} onPointerMove={move} onPointerUp={e=>{move(e);finish(e)}} onPointerCancel={finish} onLostPointerCapture={finish}>
        <Thumbnail id={id} index={row.index} size={512} label={row.name}/>
        {goodCrop && <i style={{left:box[0]*100+'%',top:box[1]*100+'%',width:(box[2]-box[0])*100+'%',height:(box[3]-box[1])*100+'%'}}/>}
      </div>
    </div>
    {!goodCrop && <Notice tone="warn">Задайте непустую рамку внутри изображения.</Notice>}
    {change.resize && !validResize(resized) && <Notice tone="warn">Укажите целые размеры от 8 до 4 096 пикселей.</Notice>}
    <details className="im-crop-controls">
      <summary><Crop/> Кадрирование и размер{change.crop && goodCrop?' · '+clipped.join(' × '):''}</summary>
      <div className="stack tight">
        <small>Выделите прямоугольник мышью или задайте координаты от левого верхнего угла. Оригинал сохранится.</small>
        <div className="grid2">
          {['Левая граница, %','Верхняя граница, %','Правая граница, %','Нижняя граница, %'].map((label,i)=><NumberField key={i} label={label}
            value={Math.round(box[i]*1000)/10} min={0} max={100} step={0.1} onChange={v=>{
              const next = [...box]
              next[i] = Math.round(v*10)/1000
              update({crop:next})
            }}/>)}
        </div>
        <div className="grid2">
          {['Ширина, пикс.','Высота, пикс.'].map((label,i)=><NumberField key={i} label={label} min={8} max={4096}
            value={resized[i]} onChange={v=>{
              const next=[...resized]; next[i]=v; update({resize:next})
            }}/>)}
        </div>
        <Toggle checked={change.keep_ratio!==false} onChange={v=>update({keep_ratio:v,resize:resized})}
          hint={change.keep_ratio!==false ? 'Обе стороны поместятся в рамку, одна может оказаться короче.' :
            'Изображение займёт всю рамку. При других пропорциях оно растянется.'}>
          Вписать с сохранением пропорций
        </Toggle>
        {!!(personal?.crop || personal?.resize) && <Button variant="ghost" icon={RotateCcw} onClick={()=>update({
          crop:undefined,resize:undefined,keep_ratio:undefined,
        })}>Сбросить размер и кадр</Button>}
        {checked.error && <Notice tone="warn">{checked.error}</Notice>}
        {checked.data && <div className="row im-after"><img src={checked.data.image} alt="После обработки"/>
          <span>После обработки · {checked.data.width} × {checked.data.height}</span></div>}
      </div>
    </details>
  </>
}

function mergeGroup(row:Picture,rules:Edit[],personal?:Edit):Edit {
  const values:Edit={index:row.index}
  for(const rule of rules) {
    if(rule.group && rule.group!==row.width+'×'+row.height)continue
    if(rule.caption)values.caption=rule.caption
    if(rule.resize){values.resize=rule.resize;values.keep_ratio=rule.keep_ratio}
    if(rule.tags)values.tags=[...new Set([...(rule.replace_tags?[]:values.tags||row.tags),...rule.tags])]
  }
  return {...values,...personal}
}

function BatchEdit({onClose,total,group,changes,save}:{onClose:()=>void,total:number,group:string,changes:Record<number,Edit>,
  save:(v:Record<number,Edit>)=>void}) {
  const [tags,setTags] = useState('')
  const [caption,setCaption] = useState('')
  const [resize,setResize] = useState(false)
  const [side,bound] = useState(512)
  const [replace,setReplace] = useState(false)
  const parsed=parseTags(tags)
  const apply = ()=>{
    // A compact rule applies on the worker to every matching frame, including
    // unseen pages. Individual edits remain explicit overrides.
    const index=Object.keys(changes).reduce((min,k)=>Math.min(min,Number(k)),0)-1
    const rule:Edit={index,group,replace_tags:replace}
    if(caption.trim())rule.caption=caption.trim()
    if(parsed.length || replace)rule.tags=parsed
    if(resize){rule.resize=[side,side];rule.keep_ratio=true}
    save({...changes,[index]:rule})
    onClose()
  }
  return <Modal title="Изменить группу" onClose={onClose} actions={<>
    <Button onClick={onClose}>Отмена</Button>
    <Button variant="primary" icon={Check} disabled={!validTags(parsed) || !parsed.length && !replace && !caption.trim() && !resize ||
      resize && !(Number.isInteger(side) && side>=8 && side<=4096)} onClick={apply}>Применить к группе</Button></>}>
    <div className="stack">
      <p>Изображений в выбранной группе с учётом всех страниц — {num(total)}. Изменения попадут в новую версию после сохранения.</p>
      <small>Индивидуальные правки имеют приоритет над групповыми.</small>
      <Field label="Общая подпись" hint="Оставьте поле пустым, чтобы сохранить разные подписи.">
        <input value={caption} maxLength={512} onChange={e=>setCaption(e.target.value)}/>
      </Field>
      <Field label="Теги через запятую" hint={tagWarning}><input value={tags} onChange={e=>setTags(e.target.value)}/></Field>
      {!validTags(parsed) && <Notice tone="warn">Сократите список тегов или длину отдельных тегов.</Notice>}
      <Toggle checked={replace} onChange={setReplace} hint="Оставьте выключенным, чтобы дополнить теги каждого снимка.">
        Заменить существующие теги
      </Toggle>
      {replace && !parsed.length && <Notice tone="warn">При пустом списке теги группы будут удалены из новой версии.</Notice>}
      <Toggle checked={resize} onChange={setResize} hint="Каждый кадр группы получит общую длину большей стороны.">
        Вписать с сохранением пропорций
      </Toggle>
      {resize && <NumberField label="Длинная сторона, пикс." min={8} max={4096} value={side} onChange={bound}
        hint="Вторая сторона рассчитывается по пропорциям кадра."/>}
    </div>
  </Modal>
}

export default function DataEditor({ctx,data,next,newDataset}:{ctx:Context,data:Item,next:()=>void,newDataset:()=>void}) {
  const { ws,set,run,busy } = ctx
  const { changes,group,page } = ws
  const [bulk,showBulk] = useState(false)
  const [dimensions,findDimensions]=useState('')
  const query = useQuery<Catalog>('imaging_dataset',{id:data.id,offset:page*pageSize,limit:pageSize,group})
  if (query.error) return <Notice tone="error">{query.error}</Notice>
  if (!query.data) return <Loading/>
  const catalog = query.data
  const visible = catalog.rows
  const row = visible.find(item=>item.index===ws.index) || visible[0]
  if(!row)return <Notice>Такой группы нет. <Button onClick={()=>set({page:0,index:0,group:''})}>Все размеры</Button></Notice>
  const edits=Object.values(changes)
  const rules=edits.filter(v=>v.index<0)
  const change=mergeGroup(row,rules,changes[row.index])
  const quantity=edits.length
  const invalid=edits.find(e=>invalidEdit(e) || e.index===row.index && e.crop && clipSize(e.crop,row).some(n=>n<1))
  const tags=change.tags ?? row.tags
  const tagError=!validTags(parseTags(tags.join(',')))
  const update=(value:Partial<Edit>)=>{
    const personal={...changes[row.index],...value,index:row.index}
    for (const key of Object.keys(value) as (keyof Edit)[]) if (personal[key]===undefined)delete personal[key]
    const pending={...changes,[row.index]:personal}
    if(Object.keys(personal).length===1)delete pending[row.index]
    set({changes:pending})
  }
  const meta=data.meta
  const sets=Object.entries(catalog.groups)
  const pageCount=Math.ceil(catalog.total/pageSize)
  const pageTo=(position:number)=>set({page:position,index:-1})
  const setGroup=(name:string)=>set({group:name,page:0,index:-1})
  return <>
    <div className="im-toolbar split">
      <div className="row">
        <strong>{data.name}</strong><span className="secondary">{num(meta.count)} изображений · {num(meta.captioned)} с подписями</span>
      </div>
      <div className="row">
        <Button variant="ghost" icon={Layers} disabled={busy || !!quantity} onClick={newDataset}>Другой набор</Button>
        {!quantity && <AutoCaption ctx={ctx} data={data}/>}
        <Button icon={Download} disabled={busy || !!quantity} onClick={()=>run('export',{item:data.id},data.name)}>Экспорт набора</Button>
        {quantity ? <Button icon={Save} variant="primary" disabled={busy||!!invalid||tagError} onClick={()=>{
          const groups=rules.map(({index:_,...rule})=>rule)
          const direct=edits.filter(change=>change.index>=0).map(e=>e.tags?{...e,tags:parseTags(e.tags.join(','))}:e)
          run('import',{source:'edit',dataset:data.id,changes:direct,groups},ws.name.slice(0,142)+' · v'+((meta.revision||1)+1))
        }}>Сохранить версию ({num(quantity)})</Button> :
          <Button icon={ArrowRight} variant="primary" data-learn="imaging-settings" disabled={busy} onClick={next}>К настройкам</Button>}
      </div>
    </div>
    {invalid && invalid.index!==row.index && <Notice tone="warn">Проверьте правки кадра № {num(invalid.index+1)}.{' '}
      <Button variant="ghost" onClick={()=>set({page:Math.floor(invalid.index/pageSize),index:invalid.index,group:''})}>Открыть кадр</Button>
    </Notice>}
    {(meta.corrupt || meta.bad_captions || meta.duplicates || meta.quality) ? <Notice tone="warn">
      Повреждённые файлы — {num(meta.corrupt)}. Пропущенные подписи — {num(meta.bad_captions)}.
      Дубликаты исключены — {num(meta.duplicates)}. Требуют проверки — {num(meta.quality)}.
    </Notice>:null}
    {!meta.captioned && <Notice>Без подписей доступно безусловное обучение. Для управления текстом добавьте подписи или теги и сохраните версию.</Notice>}
    {rules.length>0 && <div className="row"><small>Групповые правки · {num(rules.length)}</small>
      <Button variant="ghost" icon={RotateCcw} onClick={()=>{
        const remaining={...changes}
        delete remaining[rules[rules.length-1].index]
        set({changes:remaining})
      }}>Отменить правку группы</Button>
    </div>}
    <div className="im-editor">
      <Panel title="Галерея" className="im-grid-panel" actions={<>
        <select aria-label="Группа по разрешению" value={group} onChange={e=>setGroup(e.target.value)}>
          <option value="">Все размеры</option>
          {sets.map(([key,count])=><option key={key} value={key}>{key} ({num(count)})</option>)}
        </select>
        {catalog.group_count>sets.length && <>
          <input aria-label="Поиск по разрешению" placeholder="1280×720" value={dimensions}
            onChange={e=>findDimensions(e.target.value.replace(/[xх]/i,'×'))}/>
          <Button disabled={!/^[1-9]\d{0,4}×[1-9]\d{0,4}$/.test(dimensions)}
            onClick={()=>setGroup(dimensions)}>Показать размер</Button>
        </>}
        <Button icon={Tags} onClick={()=>showBulk(true)} disabled={busy || rules.length>=256}>Изменить группу</Button></>}>
        <div className="im-grid">
          {visible.map(r=><button type="button" className={changes[r.index]?.exclude?'im-excluded':''}
            aria-pressed={r.index===row.index} key={r.index} onClick={()=>set({index:r.index})}>
            <Thumbnail id={data.id} index={r.index}/>
            <span>{(mergeGroup(r,rules,changes[r.index]).caption ?? r.caption) || r.name}</span>
            {(r.issues.length>0 || changes[r.index]) && <i>{changes[r.index]?.exclude?<ImageOff/>:changes[r.index]?<Check/>:'!'}</i>}
          </button>)}
        </div>
        {pageCount>1 && <div className="row im-pagination">
          <Button icon={ChevronLeft} title="Назад" disabled={page<=0} onClick={()=>pageTo(page-1)}/>
          <span>{num(page+1)} / {num(pageCount)}</span>
          {pageCount>9 && <input aria-label="Перейти на страницу" type="number" min={1} max={pageCount} style={{width:'7.6em'}}
            key={page} defaultValue={page+1} onKeyDown={e=>{
              if(e.key==='Enter' && e.currentTarget.checkValidity() && e.currentTarget.value)pageTo(e.currentTarget.valueAsNumber-1)
            }}/>} 
          <Button icon={ChevronRight} title="Вперёд" disabled={page>=pageCount-1} onClick={()=>pageTo(page+1)}/>
        </div>}
      </Panel>
      <section className="panel stack im-details">
        <div className="split"><strong>{row.name}</strong><small>{row.width} × {row.height}</small></div>
        {!!row.issues.length && <span className="warning">{row.issues.map(i=>issueLabel[i]).join(' · ')}</span>}
        <CropEditor key={row.index} id={data.id} row={row} change={change} personal={changes[row.index]} update={update}/>
        <Field label="Подпись" hint="Опишите объект и его признаки. При обучении с текстом теги дополнят подпись."><textarea rows={2} maxLength={512} value={change.caption ?? row.caption}
          placeholder="Что изображено на снимке?" onChange={e=>update({caption:e.target.value})}/></Field>
        <Field label="Теги через запятую" hint={tagWarning}><input value={tags.join(',')}
          onChange={e=>update({tags:e.target.value.split(',')})}
          onBlur={e=>{if(changes[row.index]?.tags)update({tags:parseTags(e.target.value)})}}/></Field>
        {tagError && <Notice tone="warn">Сократите список тегов или длину отдельных тегов.</Notice>}
        <Toggle checked={!!change.exclude} onChange={value=>update({exclude:value})}
          hint="Исходный файл и предыдущая версия набора сохранятся.">Исключить из новой версии</Toggle>
        {changes[row.index] && <Button variant="ghost" icon={RotateCcw} onClick={()=>{
          const remaining={...changes};delete remaining[row.index];set({changes:remaining})
        }}>Сбросить правки кадра</Button>}
      </section>
    </div>
    {bulk && <BatchEdit total={catalog.total} group={group} changes={changes} save={changes=>set({changes})} onClose={()=>showBulk(false)}/>}
  </>
}
