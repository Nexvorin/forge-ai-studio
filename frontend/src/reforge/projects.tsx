import { useEffect, useRef, useState } from 'react'
import { ArrowRight, BookOpen, Box, Camera, Check, ChevronRight, CircleAlert, CircleDashed, Clock3, Database, ImagePlus, Layers3, MessageSquareText, Network, Pause, Play, Square } from 'lucide-react'
import { active, api, dateTime, itemRoute, kindText, num, statusText, useAction, useQuery, useStudio, type Dict, type Item, type Job, type PageId, type StudioState } from '../studio'
import { Button, Empty, Meter, Notice, Panel, Readings } from '../ui'
import { useRecordMenu } from '../RecordMenu'
import Chart from '../Chart'
import { JobControls } from '../runs'
import './projects.css'

export const trainJob = (job: Job) => ['train','vision_train','imaging_train'].includes(job.kind)
export const jobTarget = (job:Job):string => job.guided ? 'guided/'+job.guided : job.kind.startsWith('distill_') ? job.params.study : job.id
export const jobPage = (job:Job): PageId => job.guided ? 'language' : job.kind.startsWith('vision_') ? 'vision' : job.kind.startsWith('imaging_') ? 'imaging' :
  job.kind === 'train' ? 'train' : job.kind.startsWith('distill_') ? 'distill' : 'queue'
export type RecordEntry = Job | Item
export const isJob = (v:RecordEntry): v is Job => 'status' in v
const direction = (record:RecordEntry) => record.kind.startsWith('vision_') ? 'vision' : record.kind.startsWith('imaging_') ? 'imaging' : 'language'

export function projectList(state:StudioState) {
  const jobs = state.jobs.filter(j=>trainJob(j) || j.kind==='imaging_generate' || j.kind==='distill_generate')
  const used = new Set(jobs.flatMap(j=>[j.result.item_id,j.params.dataset,j.params.output_id,...(j.params.sources||[]).map((s:Dict)=>s.id)]))
  const runs = new Set(jobs.map(j=>j.id))
  const items = state.items.filter(i=>['model','vision_model','imaging_model','dataset','vision_dataset','imaging_dataset','imaging_result'].includes(i.kind) && !used.has(i.id) && !runs.has(i.meta.job_id))
  return ([...items,...jobs] as RecordEntry[]).sort((a,b)=>Number(isJob(b)&&active(b))-Number(isJob(a)&&active(a)) || b.updated-a.updated)
}

function petProject(record:RecordEntry) {
  return record.kind.startsWith('vision_') && (isJob(record) ? record.params.pets : record.meta.pets)
}

function Thumbnail({record,parcels,pets,compact}:{record:RecordEntry,parcels:Set<string>,pets?:string[],compact:boolean}) {
  const group = direction(record)
  const id = isJob(record) ? record.params.dataset || record.result.item_id : record.id
  const encoder = record.kind==='imaging_encoder' || record.kind==='imaging_encoder_import'
  const Icon = encoder ? Network : group === 'imaging' ? ImagePlus : group==='vision' ? Camera : record.kind==='dataset' ? Database : MessageSquareText
  const parcel = group==='language' && (isJob(record) ? record.params.sources?.length===1 && parcels.has(record.params.sources[0].id) : parcels.has(record.id))
  const linked = Boolean(id && group!=='language' && !encoder && !petProject(record))
  // A large project library must not decode every photo as soon as the page opens.
  const frame=useRef<HTMLSpanElement>(null)
  const [visible,show]=useState(false)
  useEffect(()=>{
    if(!compact||!linked||!frame.current)return
    const observer=new IntersectionObserver(([entry])=>show(entry.isIntersecting),{rootMargin:'240px'})
    observer.observe(frame.current)
    return ()=>observer.disconnect()
  },[compact,linked])
  const query = useQuery<{image:string}>(group + '_thumbnail', linked && (!compact||visible) ? {id,size:200,index:0} : null)
  return <span ref={frame} className={'project-thumb '+group} aria-hidden="true">
    {parcel ? <img src="/art/parcel.jpg" alt=""/> : petProject(record)&&pets?.length ?
      pets.map((image,i)=><img key={i} src={image} alt="" className="pet-preview"/>) :
      query.data?.image ? <img src={query.data.image} alt=""/> : <Icon/>}
  </span>
}

function when(updated:number) {
  const today = new Date()
  const date = new Date(updated*1000)
  return today.toDateString()===date.toDateString() ? 'Сегодня, '+date.toLocaleTimeString(
    document.documentElement.lang === 'en' ? 'en-US' : 'ru-RU', {hour:'2-digit',minute:'2-digit'}) : dateTime(updated)
}
export function ProjectRows({ records, selected, onSelect }: {records:RecordEntry[], selected?:string, onSelect?:(record:RecordEntry)=>void}) {
  const { go,refresh,state } = useStudio()
  const parcels=new Set(state.items.filter(item=>item.kind==='dataset'&&item.meta.example==='parcels').map(item=>item.id))
  const pets=useQuery<{images:string[]}>('vision_example',records.some(petProject)?{task:'classification'}:null)
  const { run,busy } = useAction()
  const {menu,show} = useRecordMenu()
  const open = (record:RecordEntry) => onSelect ? onSelect(record) : isJob(record)
    ? go(jobPage(record),jobTarget(record))
    : go(itemRoute[record.kind],record.id)
  return <div className="project-list">
    {records.map(record=>{
      const job = isJob(record) ? record : null
      const status = job?.status || (!isJob(record) && record.meta.draft ? 'draft' : 'available')
      const Icon = status==='completed' || status==='available' ? Check : status==='failed' || status==='interrupted' ? CircleAlert :
        status==='paused' ? Pause : status==='stopped' ? Square : status==='queued' ? Clock3 : status==='running' ? CircleDashed : Layers3
      const label = job ? (job.status==='running' ? (trainJob(job) ? 'Обучение' : 'В работе') +
        (job.progress==null ? '' : ' ('+num(job.progress*100)+'%)') : job.status==='completed'?'Завершён':statusText[job.status]) : status==='draft' ? 'Черновик' : 'Сохранён'
      return <div key={record.id} className={'project-entry'+(selected===record.id?' selected':'')}>
        <button type="button" className="open-project" onClick={()=>open(record)}
          aria-pressed={onSelect ? selected===record.id : undefined} onContextMenu={event=>show(event,record)}>
          <Thumbnail record={record} parcels={parcels} pets={pets.data?.images} compact={records.length>12}/><strong title={record.name}>{record.name}</strong>
          <span className={'project-badge '+status}><Icon/>{label}</span>
          <time dateTime={new Date(record.updated*1000).toISOString()}>{when(record.updated)}</time>
          <ChevronRight className="project-arrow"/>
        </button>
        {job && ['paused','interrupted'].includes(job.status) && <Button icon={Play} variant="ghost" busy={busy}
          title="Продолжить обучение" onClick={()=>run(async()=>{ await api('control',{id:job.id,action:'resume'}); await refresh() })}/>}
      </div>
    })}
    {menu}
  </div>
}

export function ModuleShelf({ kind }: {kind:'models'|'datasets'}) {
  const { state,go, target } = useStudio()
  const [filter,choose] = useState(target==='vision' || target==='imaging' ? target : 'all')
  const [query,search] = useState('')
  const models=kind==='models'
  const entries = state.items.filter(item=>item.kind.endsWith(models?'_model':'_dataset') ||
    (models && ['imaging_result','imaging_encoder'].includes(item.kind)))
  const filtered = entries.filter(row=>(filter==='all'||direction(row)===filter) && row.name.toLocaleLowerCase().includes(query.toLocaleLowerCase().trim()))
  return <details className="module-shelf panel" open={Boolean(entries.length) && (!target || target==='vision' || target==='imaging')}>
    <summary><span><Box/>{models?'Модели и результаты для изображений':'Датасеты изображений'} · {num(entries.length)}</span></summary>
    <div className="stack">
      <div className="row">
        <Button onClick={()=>go('vision')} icon={Camera}>Распознавание</Button>
        <Button onClick={()=>go('imaging')} icon={ImagePlus}>Генерация изображений</Button>
        {!!entries.length && <>
          <select aria-label="Направление" value={filter} onChange={e=>choose(e.target.value)}>
            <option value="all">Все направления</option><option value="vision">Распознавание</option><option value="imaging">Генерация изображений</option>
          </select>
          <input type="search" value={query} onChange={e=>search(e.target.value)} aria-label="Поиск по названию" placeholder="Поиск по названию"/>
        </>}
      </div>
      {filtered.length>0 ? <ProjectRows records={filtered}/> : <small>{entries.length?'Совпадений нет':'Здесь появятся сохранённые версии.'}</small>}
    </div>
  </details>
}

export function CompareRuns({ jobs }: {jobs:Job[]}) {
  const [a,chooseA] = useState(jobs[0]?.id || '')
  const first = jobs.find(j=>j.id===a) || jobs[0]
  const family = (j:Job)=>j.kind + ':' + (j.params.task ?? j.result.task ?? 'default')
  const others = jobs.filter(j=>j.id!==first?.id && family(j)===family(first))
  const [b,chooseB] = useState(others[0]?.id || '')
  const second = others.find(j=>j.id===b) || others[0]
  const left=useQuery<{metrics:Dict[]}>('history',first?{id:first.id,limit:800}:null)
  const right=useQuery<{metrics:Dict[]}>('history',second?{id:second.id,limit:800}:null)
  const [value,setValue] = useState('loss')
  const candidates = ['loss','val_loss','accuracy','map50','iou','f1','lr','tps','images_per_second']
  const choices = candidates.filter(k=>[left,right].every(q=>q.data?.metrics.some(m=>Number.isFinite(m[k]))))
  const key = choices.includes(value)?value:choices[0]
  const rows = new Map<number,Dict>()
  for (const [k,q] of [['a',left],['b',right]] as const) {
    for (const m of q.data?.metrics || []) {
      if (Number.isFinite(m[key])) rows.set(m.step, {...rows.get(m.step),step:m.step,[k]:m[key]})
    }
  }
  const pick = (list:Job[], current:Job|undefined, setter:(id:string)=>void, label:string)=><label className="field">{label}
    <select value={current?.id||''} onChange={e=>setter(e.target.value)}>
      {!list.length && <option value="">Нет второй версии</option>}
      {list.map(j=><option key={j.id} value={j.id}>{j.name} · {dateTime(j.created)}</option>)}
    </select></label>
  return <Panel title="Сравнить запуски" className="stack">
    <div className="grid2">{pick(jobs,first,chooseA,'Первый запуск')}{pick(others,second,chooseB,'Второй запуск')}</div>
    {(left.error || right.error) && <Notice tone="error">{left.error || right.error}</Notice>}
    {!second ? <p>Выберите направление с двумя запусками одной задачи.</p> : key ? <>
      <select aria-label="Метрика" value={key} onChange={e=>setValue(e.target.value)}>{choices.map(k=><option key={k}>{k}</option>)}</select>
      <Chart data={[...rows.values()].sort((x,y)=>x.step-y.step)} title={key} controls
        series={[{key:'a',name:first.name,sparse:true},{key:'b',name:second.name,sparse:true}]}/>
      <div className="grid2">{[first,second].map(j=><Readings key={j.id} rows={[
        ['Устройство',j.device.toUpperCase()],['Размер батча',j.params.train?.batch_size??j.params.batch_size??'—'],
        ['Темп обучения',j.params.train?.lr??j.params.lr??'—'],['Шаг',j.latest?.step??'—'],
      ]}/>)}</div>
    </> : <p>{left.loading || right.loading ? 'Загружаем данные':'Нет общих измерений'}</p>}
  </Panel>
}

export function CurrentTasks() {
  const {state,go} = useStudio()
  const tasks=state.jobs.filter(active)
  if(!tasks.length && !state.queue_paused) return null
  return <section className="active-tasks">
    <div className="split"><h2>{state.queue_paused ? 'Очередь на паузе':'Активные задачи'}</h2>
      <button className="text-link" onClick={()=>go('queue')}>Очередь обучения <ArrowRight/></button></div>
    {tasks.slice(0,3).map(j=><div key={j.id} className="active-task">
      <button type="button" onClick={()=>go(jobPage(j),jobTarget(j))}>
        <span className="split"><strong>{j.name}</strong><span>{j.progress!=null?num(j.progress*100)+'%':j.stage}</span></span>
        <Meter label={kindText[j.kind]||j.name} value={j.progress}/>
      </button><JobControls job={j}/>
    </div>)}
  </section>
}

export function NoProjects() {
  const {learn} = useStudio()
  return <Empty icon={BookOpen} title="Здесь появятся ваши проекты"
    actions={<Button onClick={()=>learn(4)}>Открыть урок<ArrowRight/></Button>}>
    Выберите направление выше или пройдите первый урок.
  </Empty>
}
