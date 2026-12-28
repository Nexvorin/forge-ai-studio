import { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowRight, Check, Plus, X } from 'lucide-react'
import { active, num, useAction, useQuery, useStudio, type Dict, type Item } from '../studio'
import { Button, Field, JobProgress, Loading, Modal, Notice, Page, Reveal } from '../ui'
import { StudySteps } from '../reforge/StudySteps'
import { TrainingMonitor } from '../reforge/TrainingMonitor'
import { useDraft } from '../reforge/useDraft'
import { SamplePreview, StartPanel } from './Common'
import { architectures, architectureTitle, attachModel, initialWorkspace, newArchitecture, openItem, transfer, type Change, type Context, type Run, type Workspace } from './flow'
import DataEditor from './DataEditor'
import TrainSettings from './TrainSettings'
import Generate from './Generate'
import './imaging.css'

export default function Imaging() {
  const { state, submit, target, go }=useStudio()
  const lesson = target==='demo' ? 6 : target==='lora'?7:undefined
  const attempt = lesson ? sessionStorage.getItem('forge-lesson-'+lesson) || '0' : ''
  const [ws,write] = useDraft<Workspace>('imaging/'+target+'/'+attempt,()=>initialWorkspace(target,state))
  const set = useCallback<Change>(next=>write(current=>({...current,...next})),[write])
  const [confirm,reset]=useState(false)
  const {busy,run:perform,error} = useAction()
  const data = state.items.find(i=>i.kind==='imaging_dataset' && i.id===ws.dataset)
  const job = state.jobs.find(j=>j.kind==='imaging_train' && j.id===ws.job)
  const pending = state.jobs.find(j=>j.id===ws.pending)
  const exported = state.jobs.find(j=>j.id===ws.exportJob)
  const member = state.items.find(i=>i.id===pending?.result?.item_id)
  const trained = state.items.find(i=>i.id===job?.result?.item_id && i.kind==='imaging_model')
  const snapshot = job && state.items.find(i=>i.kind==='imaging_model' && i.meta.snapshot && i.meta.job_id===job.id)
  const working = busy || !!pending && active(pending)
  const rec = useRef(ws.result && !ws.options.prompt ? ws.result:'')
  const recipe = useQuery<Dict>('imaging_recipe',rec.current ? {id:rec.current}:null)
  useEffect(()=>{
    if (recipe.data && rec.current) {
      rec.current=''
      set({options:recipe.data})
    }
  },[recipe.data,set])
  useEffect(()=>{
    if (!pending || pending.status!=='completed' || !member) return
    write(current=>current.pending===pending.id ? {...current,...openItem(member,current,pending)} : current)
  },[member,pending,write])
  const previous = useRef(ws.step)
  useEffect(()=>{
    if (previous.current!==ws.step) {
      previous.current=ws.step
      document.querySelector('main')?.scrollTo(0,0)
    }
  },[ws.step])
  const run:Run = (kind,params,label)=>perform(async()=>{
    const name = (label || ws.name).trim().slice(0,170)
    const result = await submit('imaging_'+kind,name,params)
    if(kind==='train')set({job:result.id,step:3,pending:'',result:''})
    else set({pending:result.id,exportJob:''})
  })
  const ctx:Context={ws,set,run,busy:working}
  const move = (step:number)=>{
    if(step===2 && !data?.meta.captioned && ws.train.mode==='scratch' && ws.train.architecture===architectures.native){
      set({step,preset:'balanced',train:{...newArchitecture(architectures.unet,false),device:ws.train.device}})
    } else if(step===4 && trained && (ws.options.model!==(trained.meta.adapter?trained.meta.base:trained.id)
      || trained.meta.adapter && ws.options.adapter!==trained.id)) {
      const options:Dict = attachModel(trained,{...ws.options,device:ws.train.device,
        prompt:ws.options.prompt || ws.train.prompt})
      set({step,options})
    } else set({step})
  }
  const check = ()=>{
    if(!trained)return
    const options:Dict = attachModel(trained,{...ws.options,device:ws.train.device,prompt:ws.train.prompt || ws.options.prompt})
    set({options,step:4,result:''})
  }
  const adapt = (model:Item,mode='lora')=>{
    const dataset = model.meta.dataset || ws.dataset
    set({dataset,step:dataset?2:1, job:'',result:'',changes:{},page:0,index:0,group:'',
      name:model.name.slice(0,136)+(mode==='condition'?' · Текст':' · LoRA'),
      train:{...ws.train,...transfer(model,mode)}})
  }
  const canEdit = ws.step===1 || ws.step===2
  const maximum = working ? 0 : Object.keys(ws.changes).length ? 1 : trained ? 4 : job ? 3 : data ? 2 : 1
  const title = ws.step===3 && job ? job.name : ws.step===4 ? 'Создать изображение' : 'Генерация изображений'
  return <Page className="imaging" title={<>{lesson && <span className="im-lesson">Урок {lesson}</span>}{title}</>}
    actions={canEdit ? <Field label="Название проекта">
      <input maxLength={150} value={ws.name} onChange={e=>set({name:e.target.value})}/>
    </Field> : <Button icon={Plus} disabled={working} onClick={()=>reset(true)}>Новый проект</Button>}>
    {(ws.step!==4 || job) && <StudySteps step={ws.step} max={maximum} onStep={step=>{
      if(!working && maximum>=step)move(step)
    }}/>}
    {error && <Notice tone="error">{error}</Notice>}
    {ws.step===1 && ws.train.encoder_id && <Notice>{ws.train.encoder?.name} · {architectureTitle(ws.train.architecture)}</Notice>}
    {pending && pending.status!=='completed' && <div className="im-pending">
      <JobProgress id={pending.id} compact/>
      {!active(pending) && <Button icon={X} title="Скрыть уведомление" onClick={()=>set({pending:''})}/>}
    </div>}
    {exported?.status==='completed' && <Notice tone="ok">
      <div className="split"><span>Экспорт завершён. Оригиналы сохранены.</span>
        <div className="row"><Reveal path={exported.result.path} label="Показать файлы"/>
          <Button icon={X} title="Скрыть уведомление" variant="ghost" onClick={()=>set({exportJob:''})}/></div>
      </div>
    </Notice>}
    {ws.step===1 && (data ?
      <fieldset className="im-fieldset stack" disabled={working}>
        <DataEditor ctx={ctx} data={data} next={()=>move(2)}
          newDataset={()=>set({dataset:'',job:'',result:'',changes:{},page:0,index:0,group:''})}/>
      </fieldset> :
      <StartPanel ctx={ctx} open={item=>set({...openItem(item,ws),name:item.name.slice(0,150)})}/>)}
    {ws.step===2 && data && <TrainSettings ctx={ctx} data={data}/>}
    {ws.step===3 && (job ? <TrainingMonitor key={job.id} job={job} lesson={lesson} metric="loss"
      preview={<SamplePreview key={job.id} job={job}/>} onTest={check}>
      {snapshot && <div className="split">
        <span>Промежуточная версия · {num(snapshot.meta.steps)} шагов</span>
        <Button onClick={()=>go('imaging',snapshot.id)}>Открыть версию</Button>
      </div>}
      {job.result?.training?.frozen_after && <Notice tone="ok">Замороженные веса проверены и совпадают с исходными.</Notice>}
      {job.status==='completed' && <div className="split secondary">
        <span>Изображений в обучении — {num(job.result.train)}. На проверке — {num(job.result.validation)}
          {job.result.held_out>job.result.validation ? ' из '+num(job.result.held_out) : ''}.</span>
        <Button icon={ArrowRight} onClick={()=>move(2)}>Настроить новый запуск</Button>
      </div>}
    </TrainingMonitor>:<Loading/>)}
    {ws.step===4 && <Generate ctx={ctx} adapt={adapt}/>}
    {confirm && <Modal title="Начать новый проект?" onClose={()=>reset(false)} actions={<>
      <Button onClick={()=>reset(false)}>Отмена</Button>
      <Button variant="primary" icon={Check} onClick={()=>{write(initialWorkspace('',state)); reset(false)}}>Новый проект</Button>
    </>}><p>Поля будут сброшены. Созданные версии, результаты и активные задачи останутся в библиотеке.</p></Modal>}
  </Page>
}
