import { useEffect, useState } from 'react'
import { ArrowLeft, Plus } from 'lucide-react'
import { useStudio, type Item, type Job } from '../studio'
import { Button, Empty, JobProgress, Notice, Page } from '../ui'
import { StudySteps } from '../reforge/StudySteps'
import { useDraft } from '../reforge/useDraft'
import Sources from './Sources'
import Review, { readyToTrain } from './Review'
import { Run, Settings } from './Training'
import Predict from './Predict'
import './vision.css'

function Workspace({target,item,job,base,draftKey}:{target:string,item?:Item,job?:Job,base?:Item,draftKey:string}){
  const {state,go}=useStudio()
  const pets=target==='pets', annotate=target==='annotate'
  const training=job?.kind==='vision_train'?job:undefined
  const prediction=job?.kind==='vision_predict'?job:undefined
  const openedModel=item?.kind==='vision_model'?item:undefined
  const model=openedModel||state.items.find(i=>i.kind==='vision_model'&&i.id===(prediction?.params.model||training?.result.item_id))
  const previous=training||state.jobs.find(row=>row.id===model?.meta.job_id)
  const dataset=item?.kind==='vision_dataset'?item:undefined
  const routed=dataset?.id||training?.params.dataset||model?.meta.dataset||''
  const [selected,select]=useDraft<string>('vision:data:'+draftKey,routed)
  const [step,advance]=useState(openedModel||prediction?4:training?3:1)
  const [importId,setImport]=useDraft('vision:import:'+draftKey,job?.kind==='vision_import'?job.id:'')
  const [choosing,change]=useState(false)
  const queued=state.jobs.find(row=>row.id===importId)
  const output=state.items.find(i=>i.id===queued?.result.item_id)
  const data=state.items.find(i=>i.id===selected&&i.kind==='vision_dataset')
  const lesson=(pets||data?.meta.pets||model?.meta.pets)?4:annotate?5:undefined
  const lessonTitle=pets?'Кошки и собаки':annotate?'Разметка объектов':'Распознавание'
  const title=step===3&&training?training.name:step===4&&model?model.name:choosing?lessonTitle:data?.name||lessonTitle
  const max=choosing?1:model?4:training?3:data&&readyToTrain(data)?2:1
  const canStep=!!data&&!!previous
  function newProject(){
    sessionStorage.setItem('forge-vision-project',String(Date.now()))
    go('vision','new')
  }
  function useItem(chosen:Item){
    if(chosen.kind==='vision_model'){go('vision',chosen.id);return}
    if(training||prediction||openedModel){go('vision',chosen.id);return}
    select(chosen.id);setImport('');change(false);advance(1)
  }
  useEffect(()=>{
    if(queued?.status==='completed'&&output)useItem(output)
  },[queued?.status,output?.id])
  function move(n:number){
    if(n===4&&model)go('vision',model.id)
    else if(n===3&&model?.meta.job_id&&!training)go('vision',model.meta.job_id)
    else if(n===1&&openedModel&&data)go('vision',data.id)
    else{change(false);advance(n)}
  }
  return <Page className="vision" title={<span className="v-title">
    {lesson&&<span className="v-lesson">Урок {lesson}</span>}{title}
  </span>} actions={step===4?<Button variant="ghost" icon={Plus} onClick={newProject}>Новый проект</Button>:undefined}>
    {(step<4||canStep)&&<StudySteps step={step} onStep={move} max={max}/>}
    {base&&step===1&&<Notice>Исходная модель · {base.name}. Выберите новый датасет. Существующие веса сохранятся.</Notice>}
    {step===1&&(choosing||!data)&&<Sources initialTask={annotate?'detection':base?.meta.task||'classification'} initialDemo={pets||annotate}
      importId={importId} setImport={setImport} choose={useItem} selected={data} draftKey={draftKey}/>}
    {step===1&&data&&!choosing&&<Review item={data} annotate={annotate} change={()=>change(true)} next={()=>advance(2)}/>}
    {step===2&&data&&<Settings item={data} base={base} previous={previous} onStart={id=>go('vision',id)}/>}
    {step===3&&training&&<Run job={training} onTest={()=>model&&go('vision',model.id)}/>}
    {step===4&&model&&<Predict model={model} initial={prediction}/>}
    {((step===4&&!model)||(step===2&&!data))&&<Notice tone="warn">Не найден связанный объект. Откройте его из библиотеки.</Notice>}
  </Page>
}

export default function Vision(){
  const {state,target,go}=useStudio()
  const [,refresh]=useState(0)
  useEffect(()=>{
    const changed=()=>refresh(n=>n+1)
    window.addEventListener('forge-lesson-start',changed)
    return ()=>window.removeEventListener('forge-lesson-start',changed)
  },[])
  const lesson=target==='pets'?4:target==='annotate'?5:undefined
  const draftKey=lesson?target+':'+(sessionStorage.getItem('forge-lesson-'+lesson)||'0'):
    target==='new'?target+':'+(sessionStorage.getItem('forge-vision-project')||'0'):target
  const job=state.jobs.find(j=>j.id===target&&j.kind.startsWith('vision_'))
  const item=state.items.find(i=>i.id===target&&i.kind.startsWith('vision_'))
  const base=target.startsWith('transfer-')?state.items.find(i=>i.id===target.slice(9)&&i.kind==='vision_model'):undefined
  if(job?.kind==='vision_export')return <Page title={job.name}>
    <JobProgress id={job.id}/>
    <Button icon={ArrowLeft} onClick={()=>go('vision',job.params.dataset||job.params.model)}>Вернуться в проект</Button>
  </Page>
  if(target&&!['pets','annotate','new'].includes(target)&&!job&&!item&&!base)return <Page title="Распознавание">
    <Empty title="Проект не найден" actions={<Button onClick={()=>go('vision')}>Создать проект</Button>}/>
  </Page>
  return <Workspace key={state.root+':'+draftKey} draftKey={draftKey} target={target} item={item} job={job} base={base}/>
}
