import { useState } from 'react'
import { ArrowLeftRight, Camera, ChevronLeft, ChevronRight, FileImage, Images, Video } from 'lucide-react'
import { active, num, useAction, useQuery, useStudio, type Dict, type Item, type Job } from '../studio'
import { Button, Empty, Field, ItemField, JobProgress, Loading, Notice, Panel, Readings, TabBar } from '../ui'
import { useDraft } from '../reforge/useDraft'
import Live from './Live'
import { Example, ExportControls, Scores, percent, taskNames, type Result, type Task } from './Visuals'

type Mode='photos'|'video'|'camera'
type Props={model:Item,initial?:Job}

function Display({id,index,select}:{id:string,index:number,select:(index:number)=>void}){
  const job=useQuery<Job>('job',{id})
  const predictions:Result[]=job.data?.result.predictions||[]
  const sample=predictions[index]
  const picture=useQuery<{image:string}>('vision_picture',sample?{id,index}:null)
  const metrics:Dict|undefined=job.data?.result.metrics
  if(job.error||picture.error)return <Notice tone="error">{job.error||picture.error}</Notice>
  if(!sample||!picture.data)return <Loading/>
  return <div className="stack">
    <div className="split">
      <strong className="truncate" title={sample.name}>{sample.name}</strong>
      {predictions.length>1&&<div className="row">
        <Button icon={ChevronLeft} title="Назад" disabled={index<=0} onClick={()=>select(index-1)}/>
        {index+1} / {predictions.length}
        <Button icon={ChevronRight} title="Вперёд" disabled={index+1>=predictions.length} onClick={()=>select(index+1)}/>
      </div>}
    </div>
    <Example sample={sample} image={picture.data.image}/>
    {metrics&&<Scores metrics={metrics} classes={sample.prediction.classes} task={sample.prediction.task}/>}
  </div>
}

function Photos({model,initial,threshold}:{model:Item,initial?:Job,threshold:number}){
  const {state,submit,toast}=useStudio()
  const {busy,run,error}=useAction()
  const [jobId,setJob]=useDraft('vision:prediction:'+model.id+':'+(initial?.id||''),initial?.id||'')
  const [index,select]=useState(0)
  const [path,setPath]=useState('')
  const job=state.jobs.find(row=>row.id===jobId)
  const waiting=busy||!!(job&&active(job))
  async function send(paths?:string[],split?:'test'|'validation'){
    if(!split&&!paths?.length)return
    const job=await submit('vision_predict',model.name.slice(0,135)+' · '+(split==='test'?'Тестовая выборка':'Проверка фото'),
      {model:model.id,threshold,paths,split})
    setJob(job.id);select(0)
  }
  return <div className="stack">
    {!window.forge&&<Field label="Путь к изображению">
      <input value={path} onChange={e=>setPath(e.target.value)}/>
    </Field>}
    <div className="row">
      <Button icon={FileImage} variant="primary" data-learn="vision-test" disabled={waiting||(!window.forge&&!path.trim())}
        onClick={()=>run(async()=>send(window.forge?await window.forge.pick('files'):[path.trim()]))}>Выбрать фото</Button>
      {!!model.meta.dataset && model.meta.tests!==0 && <Button icon={Images} disabled={waiting}
        onClick={()=>run(()=>send(undefined,'test'))}>Проверить тестовую выборку</Button>}
    </div>
    {model.meta.tests===0&&<small>В тестовой выборке нет проверенных кадров. Добавьте свои фотографии для проверки.</small>}
    <div className="v-test-area" onDragOver={e=>e.preventDefault()} onDrop={e=>{
      e.preventDefault()
      if(!window.forge||waiting)return
      const paths=Array.from(e.dataTransfer.files).map(f=>window.forge!.path(f))
      if(!paths.length){toast('Выберите изображения.','info');return}
      run(()=>send(paths))
    }}>
      {job?.status==='completed'?<Display id={job.id} index={index} select={select}/>:job?
        <JobProgress id={job.id}/>:<Empty icon={Images} title="Проверьте модель на новых фотографиях">
          {window.forge?'Перетащите до 64 изображений или нажмите «Выбрать фото».':'Укажите полный путь к изображению на этом компьютере.'}
        </Empty>}
    </div>
    {error&&<Notice tone="error">{error}</Notice>}
  </div>
}

export default function Predict({model,initial}:Props){
  const {go}=useStudio()
  const [mode,choose]=useState<Mode>('photos')
  const [threshold,change]=useState(.25)
  const {meta}=model
  const metric = meta.metric==='accuracy'?'Accuracy':meta.metric==='map50'?'mAP@0.50':'mIoU'
  return <section className="v-predict">
    <Panel title="Проверка модели">
      <div className="stack">
        <TabBar<Mode> label="Источник изображения" value={mode} onChange={choose} tabs={[
          ['photos',<><Images/>Фото</>],['video',<><Video/>Видео</>],['camera',<><Camera/>Камера</>],
        ]}/>
        {meta.task==='detection'&&<label className="v-range">Порог уверенности
          <input type="range" min=".01" max=".99" step=".01" value={threshold} onChange={e=>change(e.target.valueAsNumber)}/>
          {percent(threshold)}
        </label>}
        {mode==='photos'?<Photos model={model} initial={initial} threshold={threshold}/>:
          <Live key={mode+model.id} model={model.id} camera={mode==='camera'} threshold={threshold}/>}
      </div>
    </Panel>
    <aside className="stack">
      <Panel title="Версия модели">
        <div className="stack">
          <ItemField label="Модель" kind="vision_model" value={model.id} onChange={id=>go('vision',id)}/>
          <Readings rows={[
            ['Задача',taskNames[meta.task as Task]],['Архитектура',meta.architecture==='resnet18'?'ResNet-18':'Forge CNN'],
            ['Параметров',num(meta.parameters)],['Классов',num(meta.classes.length)],
            ...(meta.metric?[[metric+' · '+'Проверка',percent(meta.score)] as [string,string]]:[]),
          ]}/>
          {!!meta.job_id && <button className="text-link" type="button" onClick={()=>go('vision',meta.job_id)}>График обучения</button>}
          <Button icon={ArrowLeftRight} onClick={()=>go('vision','transfer-'+model.id)}>Перенести обучение</Button>
          {meta.backbone_origin&&<small>{meta.backbone_origin.id} · {meta.backbone_origin.license}</small>}
          {meta.pets&&<small>Тест включает лишь несколько фотографий. Даже высокая точность на них не гарантирует качество на других снимках.</small>}
        </div>
      </Panel>
      <Panel title="Сохранение">
        <div className="stack">
          <p>Модель сохранена в библиотеке. Для переноса экспортируйте веса Safetensors вместе с model.json.</p>
          <ExportControls item={model}/>
        </div>
      </Panel>
    </aside>
  </section>
}
