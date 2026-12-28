import { useState } from 'react'
import { ArrowDownToLine, Cpu, Dice5, Gauge, Layers, Leaf, Play, Sparkles } from 'lucide-react'
import { active, bytes, num, useAction, useQuery, useStudio, type Dict, type Item, type Job } from '../studio'
import { Button, CopyButton, Field, ItemField, JobProgress, Notice, NumberField, Panel, PathInput, Readings, Toggle } from '../ui'
import { TrainingMonitor } from '../reforge/TrainingMonitor'
import { CudaGuide } from '../reforge/CudaGuide'
import { useDraft } from '../reforge/useDraft'
import { Example, Scores, type Result, type Task } from './Visuals'

type Preset='quick'|'eco'|'balanced'|'quality'
type StartingPoint='scratch'|'library'|'resnet'|'local'
type TrainOptions={
  architecture:string,size:number,batch_size:number,accumulation:number,epochs:number,learning_rate:number,weight_decay:number,
  optimizer:string,scheduler:string,precision:string,device:string,checkpointing:boolean,freeze:boolean,
  threads:number,threshold:number,seed:number,save_every:number,flip:boolean,brightness:number,contrast:number,color:number,
}
type Draft={train:TrainOptions,preset:Preset|'custom',source:StartingPoint,base:string,weights:string,auto:boolean,name:string}
const choices:[Preset,typeof Gauge,string][]=[
  ['quick',Gauge,'Быстрый эксперимент'],['eco',Leaf,'Экономия памяти'],
  ['balanced',Layers,'Сбалансированный'],['quality',Sparkles,'Высокое качество'],
]
function preset(key:Preset,item:Item,resnet:boolean){
  const dense=item.meta.task!=='classification'
  const settings={
    quick:{epochs:resnet?2:3,size:resnet?96:64,batch_size:8,accumulation:1,checkpointing:false},
    eco:{epochs:resnet?3:10,size:resnet?128:64,batch_size:2,accumulation:4,checkpointing:true},
    balanced:{epochs:resnet?3:dense?12:20,size:resnet?160:dense?96:64,batch_size:8,accumulation:1,checkpointing:false},
    quality:{epochs:resnet?8:28,size:resnet?224:128,batch_size:8,accumulation:1,checkpointing:false},
  }
  return settings[key]
}

function initial(item:Item,base?:Item,previous?:Job):Draft{
  const resnet=base?.meta.architecture==='resnet18'
  const p=previous?.params
  const train:TrainOptions=p?.train || {
    architecture:resnet?'resnet18':'small',optimizer:'adamw',scheduler:'cosine',precision:'auto',
    device:'cpu',learning_rate:base ? .0005 : .002,weight_decay:.0001,freeze:false,threads:2,threshold:.25,seed:42,
    save_every:100,flip:true,brightness:.1,contrast:.1,color:.05,...preset('balanced',item,resnet),
  }
  return {train,preset:p?'custom':'balanced',base:p?.base||base?.id||'',weights:p?.weights||'',
    source:p?.download?'resnet':p?.weights?'local':p?.base||base?'library':'scratch',auto:!p,name:previous?.name||item.name}
}

type SourceCard={source:{id:string,name:string,url:string,license:string,files:{path:string,bytes:number,sha256:string}[]},free:number,reserve:number}

function DownloadWeights({card,ready}:{card?:SourceCard,ready:boolean}){
  const {state,submit}=useStudio()
  const {run,busy,error}=useAction()
  const [accepted,set]=useState(false)
  const [jobId,setJob]=useDraft('vision:resnet:download','')
  const job=state.jobs.find(row=>row.id===jobId)
  if(ready)return <Notice tone="ok">Веса ResNet-18 доступны в библиотеке. При старте Forge проверит SHA-256.</Notice>
  if(!card)return <small>Читаем сведения о компоненте…</small>
  const file=card.source.files[0]
  const fits=card.free>=file.bytes+card.reserve
  return <div className="stack tight v-source-license">
    <strong>{card.source.id}</strong>
    <div className="row"><small className="v-plain-url">{card.source.url}</small><CopyButton text={card.source.url}/></div>
    <small>Лицензия карточки · {card.source.license} · ImageNet-1K</small>
    <small>Вес файла · {bytes(file.bytes)}. На диске нужно {bytes(file.bytes+card.reserve)} с учётом резерва. Свободно {bytes(card.free)}.</small>
    <details><summary>SHA-256</summary><code>{file.sha256}</code></details>
    <Toggle checked={accepted} onChange={set}>Я проверил условия лицензии и разрешаю загрузку с Hugging Face.</Toggle>
    <Button icon={ArrowDownToLine} disabled={!accepted||!fits||!!(job&&active(job))} busy={busy} onClick={()=>run(async()=>{
      const next=await submit('download',card.source.name,{source:card.source,
        options:{files:[file.path],license_confirmed:true,max_bytes:file.bytes,parallel:1}})
      setJob(next.id)
    })}>Загрузить веса ResNet-18</Button>
    {!fits&&<Notice tone="warn">Не хватает места на диске с учётом резерва.</Notice>}
    {error&&<Notice tone="error">{error}</Notice>}
    {job && <JobProgress id={job.id} compact/>}
  </div>
}

function Augmentations({item,train,set}:{item:Item,train:TrainOptions,set:(p:Partial<TrainOptions>)=>void}){
  const [seed,next]=useState(12)
  const {flip,brightness,contrast,color}=train
  const query={id:item.id,index:0,size:288}
  const before=useQuery<{image:string}>('vision_thumbnail',query)
  const after=useQuery<{image:string}>('vision_augment',{...query,flip,brightness,contrast,color,seed},0,160)
  const fields:[keyof Pick<TrainOptions,'brightness'|'contrast'|'color'>,string][]=[
    ['brightness','Яркость'],['contrast','Контраст'],['color','Насыщенность'],
  ]
  return <Panel title="Аугментации" actions={<Button variant="ghost" title="Другой вариант" icon={Dice5} onClick={()=>next(seed+1)}/>}>
    <div className="stack">
      <div className="v-augment">
        {[before.data?.image,after.data?.image||after.previous?.image].map((src,i)=>
          <figure key={i}>{src&&<img src={src} alt=""/>}<figcaption>{i?'Вариант':'Оригинал'}</figcaption></figure>)}
      </div>
      {(after.error||before.error)&&<Notice tone="error">{after.error||before.error}</Notice>}
      <Toggle checked={train.flip} onChange={flip=>set({flip})}>Отражать по горизонтали с вероятностью 50%</Toggle>
      {fields.map(([key,label])=><label key={key} className="v-range">
        {label}<input type="range" min="0" max=".5" step=".05" value={train[key]} onChange={e=>set({[key]:e.target.valueAsNumber})}/>
        <span>±{num(train[key]*100)}%</span>
      </label>)}
      <small>Случайные изменения применяются только при обучении. Исходные кадры и проверка остаются без изменений.</small>
    </div>
  </Panel>
}

export function Settings({item,base,previous,onStart}:{item:Item,base?:Item,previous?:Job,onStart:(id:string)=>void}){
  const {state,expert,submit}=useStudio()
  const [draft,setDraft]=useDraft('vision:settings:'+item.id+':'+(base?.id||previous?.id||''),()=>initial(item,base,previous))
  const {train,source}=draft
  const {run,busy,error}=useAction()
  const sourceCard=useQuery<SourceCard>('vision_source',source==='resnet'||source==='local'?{}:null)
  const donor=state.items.find(i=>i.kind==='vision_model'&&i.id===draft.base)
  const downloaded=sourceCard.data&&state.items.find(item=>item.kind==='download'&&item.meta.files?.some((f:Dict)=>
    f.sha256===sourceCard.data!.source.files[0].sha256&&f.path==='model.safetensors'))
  const external=source==='resnet'||source==='local'
  const sourceReady=source==='scratch'||source==='library'&&!!donor||source==='local'&&!!draft.weights||
    source==='resnet'&&!!downloaded
  const params={dataset:item.id,revision:item.meta.revision,train,
    base:source==='library'?donor?.id:undefined,weights:source==='local'?draft.weights:undefined,
    download:source==='resnet'?downloaded?.id:undefined}
  const plan=useQuery<Dict>('vision_estimate',sourceReady?params:null,0,180)
  const batch=draft.auto?Math.max(1,Math.min(train.batch_size,plan.data?.recommended_batch??train.batch_size)):train.batch_size
  const gpu=state.hardware.gpus.find(g=>train.device==='cuda:'+g.index)
  const gpuError=train.device==='cpu'?null:!gpu?'Устройство недоступно. Выберите CPU.':gpu.training_blocked||gpu.blocked
  function select(changes:Partial<Draft>){setDraft(old=>({...old,...changes}))}
  function update(p:Partial<TrainOptions>){setDraft(old=>({...old,preset:'custom',train:{...old.train,...p}}))}
  function startFrom(next:StartingPoint,donor?:Item){
    const pretrained=next==='resnet'||next==='local'
    const resnet=pretrained||donor?.meta.architecture==='resnet18'
    const profile=draft.preset==='custom'?'balanced':draft.preset
    select({source:next,base:donor?.id||'',preset:profile,train:{...train,...preset(profile,item,resnet),
      architecture:resnet?'resnet18':'small',freeze:pretrained,
      learning_rate:pretrained ? .003 : donor ? .0005 : .002}})
  }
  function launch(){
    run(async()=>{
      const job=await submit('vision_train',draft.name.trim(),{...params,train:{...train,batch_size:batch}})
      onStart(job.id)
    })
  }
  return <form className="v-settings" onSubmit={e=>{e.preventDefault();launch()}}>
    <div className="stack">
      <Panel title="Как обучать модель">
        <div className="stack">
          <Field label="Название запуска"><input required value={draft.name} maxLength={160} onChange={e=>select({name:e.target.value})}/></Field>
          <Field label="Начальные веса" hint="Перенос позволяет использовать уже знакомые модели признаки. Свою модель можно обучить заново без сети.">
            <select value={source} onChange={e=>startFrom(e.target.value as StartingPoint)}>
              <option value="scratch">С нуля · без интернета</option>
              <option value="resnet">ResNet-18 · ImageNet</option>
              {state.items.some(i=>i.kind==='vision_model')&&<option value="library">Из библиотеки Forge</option>}
              <option value="local">ResNet-18 · локальный файл</option>
            </select>
          </Field>
          {source==='library'&&<ItemField kind="vision_model" label="Исходная модель" value={draft.base}
            onChange={id=>startFrom('library',state.items.find(item=>item.id===id))}
            hint="При смене задачи или классов переносятся только слои извлечения признаков."/>}
          {source==='local'&&<>
            <PathInput label="Путь к model.safetensors" value={draft.weights} onChange={weights=>select({weights})}/>
            <small>Подходит проверенная версия timm/resnet18.a1_in1k. SHA-256 · {sourceCard.data?.source.files[0].sha256}</small>
          </>}
          {source==='resnet'&&!sourceCard.error&&<DownloadWeights card={sourceCard.data} ready={!!downloaded}/>}
          {sourceCard.error&&<Notice tone="error">{sourceCard.error}</Notice>}
          {source!=='scratch'&&<Toggle checked={train.freeze} onChange={freeze=>update({freeze})}
            hint="Обновлять только новые слои модели.">Заморозить исходные слои</Toggle>}
          {item.meta.pets&&<small>48 фотографий достаточно для знакомства со студией. Для новых фотографий попробуйте перенос с ResNet-18 или соберите больший набор.</small>}
          <div className="v-presets" role="group" aria-label="Готовые настройки">
            {choices.map(([key,Icon,title])=><button type="button" key={key} aria-pressed={draft.preset===key}
              onClick={()=>select({preset:key,auto:true,train:{...train,...preset(key,item,train.architecture==='resnet18')}})}>
              <Icon/>{title}
            </button>)}
          </div>
          <div className="grid2">
            <Field label="Устройство" hint={state.hardware.cpu_only && state.hardware.gpus.length
              ? 'Студия видит карту. Для обучения на ней нужно добавить CUDA через установщик.' : undefined}>
              <select value={train.device} onChange={e=>update({device:e.target.value,precision:'auto'})}>
                <option value="cpu">CPU</option>
                {train.device!=='cpu'&&!gpu&&<option value={train.device} disabled>{train.device} · недоступно</option>}
                {state.hardware.gpus.map(g=><option key={g.index} value={'cuda:'+g.index} disabled={!!g.training_blocked || !!g.blocked}>
                  {g.name}{g.training_blocked || g.blocked ? ' · недоступно' : ''}
                </option>)}
              </select>
            </Field>
            <NumberField label="Эпохи" value={train.epochs} min={1} max={1000} onChange={epochs=>update({epochs})}
              hint="Сколько раз пройти по обучающей выборке."/>
          </div>
          {gpuError&&<Notice tone="warn">{gpuError}</Notice>}
          <CudaGuide/>
        </div>
      </Panel>
      {expert && <Panel title="Параметры обучения">
        <div className="grid2">
          <Field label="Архитектура" hint="Компактная сеть требует меньше памяти. У ResNet-18 больше слоёв и есть готовые веса.">
            <select value={train.architecture} disabled={source!=='scratch'}
              onChange={e=>update({architecture:e.target.value,size:Math.max(64,train.size)})}>
              <option value="small">Forge CNN</option><option value="resnet18">ResNet-18</option>
            </select>
          </Field>
          <Field label="Разрешение входа" hint="Студия приводит кадры к квадрату. Более крупные изображения требуют больше памяти.">
            <select value={train.size} onChange={e=>update({size:Number(e.target.value)})}>
              {[32,64,96,128,160,192,224,256,320,384,448,512].filter(n=>n>32||train.architecture!=='resnet18').map(n=>
                <option key={n} value={n}>{n} × {n} px</option>)}
            </select>
          </Field>
          <Field label="Оптимизатор"><select value={train.optimizer} onChange={e=>update({optimizer:e.target.value})}>
            <option value="adamw">AdamW</option><option value="sgd">SGD · Momentum</option>
          </select></Field>
          <Field label="Расписание темпа"><select value={train.scheduler} onChange={e=>update({scheduler:e.target.value})}>
            <option value="cosine">Косинусное снижение</option><option value="constant">Постоянный темп</option>
          </select></Field>
          <NumberField label="Скорость обучения" min={1e-7} max={.2} step="any" value={train.learning_rate}
            onChange={learning_rate=>update({learning_rate})} hint="Сила изменения весов. Снизьте при резких скачках ошибки."/>
          <NumberField label="Затухание весов" min={0} max={1} step="any" value={train.weight_decay}
            onChange={weight_decay=>update({weight_decay})} hint="Ограничивает рост весов для борьбы с переобучением."/>
          <NumberField label="Размер батча" min={1} max={256} value={train.batch_size} onChange={batch_size=>update({batch_size})}
            hint="Число изображений, которые модель обрабатывает вместе. Большой батч требует больше памяти."/>
          <NumberField label="Накопление градиентов" min={1} max={64} value={train.accumulation}
            onChange={accumulation=>update({accumulation})} hint="Сколько батчей обработать перед одним обновлением весов."/>
          <Field label="Точность"><select value={train.precision} onChange={e=>update({precision:e.target.value})}>
            <option value="auto">Автоматически</option><option value="fp32">FP32</option>
            {train.device!=='cpu'&&<><option value="bf16">BF16</option><option value="fp16">FP16</option></>}
          </select></Field>
          <NumberField label="Потоки CPU" min={1} max={64} value={train.threads} onChange={threads=>update({threads})}/>
          <NumberField label="Начальное число" min={0} max={2147483647} value={train.seed} onChange={seed=>update({seed})}/>
          <NumberField label="Сохранять каждые N шагов" min={1} max={10000} value={train.save_every}
            onChange={save_every=>update({save_every})} hint="Две последние точки помогают восстановиться после сбоя. Каждая эпоха тоже сохраняется."/>
          {item.meta.task==='detection'&&<NumberField label="Порог уверенности" min={.01} max={1} step="any" value={train.threshold}
            onChange={threshold=>update({threshold})} hint="Минимальная уверенность для вывода рамки. Не влияет на расчёт mAP."/>}
          <Toggle checked={draft.auto} onChange={auto=>select({auto})}>Уменьшать батч с учётом свободной памяти</Toggle>
          <Toggle checked={train.checkpointing} onChange={checkpointing=>update({checkpointing})}>Экономить память пересчётом активаций</Toggle>
        </div>
      </Panel>}
    </div>
    <div className="stack">
      <Panel title={<><Cpu/>Оценка ресурсов</>}>
        <div className="stack">
          <Readings rows={[
            ['Архитектура',train.architecture==='resnet18'?'ResNet-18':'Forge CNN'],
            ['Разрешение',train.size+' × '+train.size],['Размер батча',num(batch)],
            ['Шагов',num(Math.ceil(item.meta.ready.train/(batch*train.accumulation))*train.epochs)],
            ['Оперативная память',bytes(plan.data?.ram_bytes)],
            ...(train.device!=='cpu'?[['Видеопамять',bytes(plan.data?.vram_bytes)] as [string,string]]:[]),
            ['На диске',bytes(plan.data?.disk_bytes)],
          ]}/>
          <small>Это предварительная оценка. Фактический расход зависит от устройства и размера исходных изображений.</small>
          {plan.data?.recommended_batch===0&&<Notice tone="warn">По оценке не хватает памяти. Снизьте разрешение или выберите другое устройство.</Notice>}
          {plan.error&&<Notice tone="error">{plan.error}</Notice>}
          {error&&<Notice tone="error">{error}</Notice>}
          <Button type="submit" icon={Play} variant="primary" data-learn="vision-start" busy={busy}
            disabled={!sourceReady||!!gpuError||!draft.name.trim()||!!plan.error||!plan.data||plan.data.recommended_batch===0}>Начать обучение</Button>
        </div>
      </Panel>
      <Augmentations item={item} train={train} set={update}/>
    </div>
  </form>
}

export function Run({job,onTest}:{job:Job,onTest:()=>void}){
  const sample=useQuery<{sample?:Result,metrics?:Dict}>('vision_sample',{id:job.id,status:job.status},active(job)?1100:0)
  const last=sample.data||sample.previous
  const task:Task=job.params.task
  const key={classification:'accuracy',detection:'map50',segmentation:'iou'}[task]
  const preview=last?.sample?.prediction?<Example compact sample={last.sample}/>:null
  return <TrainingMonitor job={job} preview={preview} metric={key} onTest={onTest} lesson={job.params.pets?4:undefined}>
    {sample.error&&<Notice tone="error">{sample.error}</Notice>}
    {job.status==='completed' && <Notice tone="ok">Сохранена модель с лучшим результатом на проверке. Шаг {num(job.result.best_step)}.</Notice>}
    {last?.metrics&&<Scores metrics={last.metrics} classes={job.params.train.classes} task={task}/>}
  </TrainingMonitor>
}
