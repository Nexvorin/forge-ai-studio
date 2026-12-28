import { useState } from 'react'
import { ArrowRight, Check, ChevronLeft, ChevronRight, FolderOpen, PencilRuler } from 'lucide-react'
import { num, useQuery, type Item } from '../studio'
import { Button, Loading, Notice, Panel } from '../ui'
import { useDraft } from '../reforge/useDraft'
import { ExportControls, paint, splitNames, taskNames, type Task } from './Visuals'
import Editor from './Editor'

type Tile={index:number,image:string,name:string,label:number|null,split:string,reviewed:boolean,objects:number}

export function readyToTrain({meta}:Item){
  const counts:number[]=meta.counts
  if(meta.represented){
    if(meta.task==='classification'&&meta.represented.train!==counts.length)return false
    if(!meta.represented.train||!meta.represented.validation)return false
  }
  return (meta.task==='classification'?counts.length>=2&&counts.every(n=>n>0):meta.annotated>0)
    &&meta.ready.train>0&&meta.ready.validation>0
}

export default function Review({item,change,next,annotate=false}:{item:Item,change:()=>void,next:()=>void,annotate?:boolean}){
  const [offset,setOffset]=useDraft('vision:gallery:'+item.id,0)
  const [open,edit]=useState<number|null>(annotate?0:null)
  const {meta}=item
  const cls=meta.task==='classification'
  const {data,error,loading}=useQuery<{rows:Tile[]}>('vision_page',{id:item.id,limit:8,offset,size:230,revision:meta.revision})
  const counts:number[]=meta.counts
  const ready=readyToTrain(item)
  return <section className="v-source-grid">
    <div className="stack">
      <Panel title={taskNames[meta.task as Task]} actions={<Button variant="ghost" icon={FolderOpen} onClick={change}>Другие данные</Button>}>
        <div className="stack">
          <div className="v-gallery">
            {data?.rows.map(row=><button type="button" className="v-tile" key={row.index}
              title={row.name} onClick={()=>edit(row.index)}>
              <img src={row.image} alt={row.name}/>
              <strong className="truncate">{cls?meta.classes[row.label!]:row.reviewed?'Объектов · '+num(row.objects):'Без разметки'}</strong>
              <small><i className={'dot-'+row.split}/>{splitNames[row.split]}</small>
            </button>)}
          </div>
          {loading && <Loading/>}
          {error && <Notice tone="error">{error}</Notice>}
          <div className="split">
            <Button icon={PencilRuler} onClick={()=>edit(offset)} data-learn="vision-editor">Открыть редактор</Button>
            <div className="row">
              <Button icon={ChevronLeft} title="Назад" disabled={!offset} onClick={()=>setOffset(offset-8)}/>
              <span>{num(offset+1)}–{num(Math.min(offset+8,meta.count))} / {num(meta.count)}</span>
              <Button icon={ChevronRight} title="Вперёд" disabled={offset+8>=meta.count} onClick={()=>setOffset(offset+8)}/>
            </div>
          </div>
        </div>
      </Panel>
      <Panel title="Версия датасета">
        <div className="stack">
          <p className="muted">Уже запущенные задачи сохраняют свою версию разметки. Исходные фотографии остаются без изменений.</p>
          <ExportControls item={item}/>
        </div>
      </Panel>
    </div>
    <div className="stack">
      <Panel title="Проверка данных">
        <div className="stack">
          <div className="v-counts">
            {Object.entries(splitNames).map(([id,label])=><div key={id}><b>{num(meta.splits[id])}</b><small>{label}</small></div>)}
          </div>
          <div className="v-class-list">
            {counts.map((count,i)=><div key={i}>
              <div className="split"><span>{meta.classes[i]}</span><strong>{num(count)}</strong></div>
              <div className="v-bar"><div style={{width:100*count/Math.max(1,...counts)+'%',background:paint(i)}}/></div>
            </div>)}
          </div>
          {!cls && <span className="v-reviewed"><Check/>Проверено · {num(meta.reviewed)} / {num(meta.count)}</span>}
          <small>Дубликаты · {num(meta.duplicates)} · Похожие кадры · {num(meta.similar)} · Повреждено · {num(meta.corrupt)}</small>
          {meta.corrupt>0 && <Notice tone="warn">Не удалось импортировать часть файлов. Проверьте формат и размер.
            {meta.issues?.length>0 && <details><summary>Примеры файлов</summary>{meta.issues.map((s:string,i:number)=><div key={i}>{s}</div>)}</details>}
          </Notice>}
          {meta.conflicts>0 && <Notice tone="warn">Одинаковое изображение встречалось в разных классах. Сохранена первая метка. Проверьте её в редакторе.</Notice>}
          {meta.imbalance && <Notice tone="warn">В классах разное число примеров. Добавьте больше данных для редких классов.</Notice>}
          {!cls&&meta.reviewed<meta.count && <Notice tone="warn">В обучение войдут только проверенные кадры. Если объектов нет, сохраните пустую разметку.</Notice>}
          {!ready && <Notice tone="info">{cls?'Нужны два класса, хотя бы одно обучающее фото каждого класса и фото для проверки.':'Разметьте изображения из обучающей и проверочной выборок.'}</Notice>}
          <Button icon={ArrowRight} variant="primary" data-learn="step-2" disabled={!ready} onClick={next}>К настройкам</Button>
        </div>
      </Panel>
    </div>
    {open!=null && <Editor item={item} initial={open} close={last=>{setOffset(Math.floor(last/8)*8);edit(null)}}/>}
  </section>
}
