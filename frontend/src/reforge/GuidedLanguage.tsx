import { useEffect, useState, type ComponentType } from 'react'
import { ArrowLeft, ArrowRight, BookText, Check, CheckCircle2, Files, FolderOpen, FolderPlus, MessagesSquare, Play, Save, ScanText } from 'lucide-react'
import { active, api, num, statusText, useAction, useQuery, useStudio, type Dict, type Job } from '../studio'
import { Button, Field, JobProgress, Loading, Notice, Page, Panel, Readings, Reveal } from '../ui'
import { DeviceField, blocked } from '../modelTools'
import type { Pipeline } from '../Pipeline'
import { LanguageProfiles } from './LanguageProfiles'
import { TrainingMonitor } from './TrainingMonitor'
import '../corpus.css'
import './guided.css'

function Steps({step}:{step:number}){
  const labels=['Задача','Данные','Просмотр','Настройки','Обучение','Проверка','Экспорт']
  return <ol className="guide-steps" aria-label="Этапы создания модели">
    {labels.map((label,i)=><li key={i} aria-current={step===i+1?'step':undefined} className={step>i+1?'passed':''}>
      <b>{step>i+1?<Check/>:i+1}</b>{label}
    </li>)}
  </ol>
}

function useStage(step:number) {
  useEffect(()=>{
    const title=document.querySelector<HTMLElement>('.guide-hub h1, .guide-run h1')
    if(!title)return
    title.setAttribute('tabindex','-1')
    title.focus({preventScroll:true})
    title.scrollIntoView({block:'nearest'})
  },[step])
}

export function GuidedSetup({Sample}:{Sample:ComponentType<{result:Dict}>}){
  const {state,go,expert} = useStudio()
  const {busy,run,error} = useAction()
  const [step,advance] = useState(1)
  const [mode,setMode] = useState('sft')
  const [name,setName] = useState('')
  const [input,setInput] = useState('')
  const [split,setSplit] = useState('document')
  const [privacy,setPrivacy] = useState('mask')
  const [device,selectDevice] = useState(()=>blocked(state.settings.device,state.hardware)?'cpu':state.settings.device || 'cpu')
  const [preview,setPreview] = useState<Dict>()
  const [drag,setDrag] = useState(false)
  const chat=mode==='sft'
  const paths=[...new Set(input.split(/\r?\n/).map(v=>v.trim().replace(/^"(.*)"$/,'$1')).filter(Boolean))]
  const prep={split:chat?'document':split,privacy,dedup:true,near_dedup:true,val_pct:10,test_pct:10,sample:10,seed:42}
  const title=name.trim() || paths[0]?.split(/[\\/]/).filter(Boolean).at(-1)?.replace(/\.[^.]+$/,'')?.slice(0,140) || ''
  const ready=!!preview?.items.length && (!chat || preview.items.some((x:Dict)=>x.kind==='chat'))
  const add=(next:string[])=>setInput([...new Set([...paths,...next.filter(Boolean)])].join('\n'))
  const inspect=()=>run(async()=>{
    const result=await api('preview',{paths,options:prep})
    setPreview(result)
    advance(3)
  })
  useStage(step)
  return <Page className="guide-hub guide-setup" title="Своя языковая модель" actions={
    step>1 && <Button icon={ArrowLeft} disabled={busy} onClick={()=>advance(step-1)}>Назад</Button>
  }>
    <Steps step={step}/>
    {error && <Notice tone="error">{error}</Notice>}
    {step===1 && <Panel title="Чему научить модель?" className="stack">
      <div className="guide-grid guide-choice">
        <button type="button" aria-pressed={chat} onClick={()=>setMode('sft')}>
          <MessagesSquare/><strong>Отвечать на вопросы</strong>{chat&&<Check/>}
          <small>Нужны диалоги или пары вопросов и ответов. Модель учится на репликах ассистента.</small>
        </button>
        <button type="button" aria-pressed={!chat} onClick={()=>setMode('pretrain')}>
          <BookText/><strong>Продолжать текст</strong>{!chat&&<Check/>}
          <small>Подготовьте тексты на одну тему. Модель будет предсказывать следующий токен.</small>
        </button>
      </div>
      <p className="secondary">Студия создаст словарь и Transformer с нуля. На небольшом наборе модель сможет освоить узкую задачу.</p>
      <div className="row">
        <Button data-learn="guide-data" variant="primary" onClick={()=>advance(2)}>Добавить свои данные<ArrowRight/></Button>
        <Button onClick={()=>go('language','demo')}>Начать с учебного примера</Button>
      </div>
    </Panel>}
    {step===2 && <div className="source-files">
      <Panel title="Исходные материалы" className="stack">
        <div className={'dropzone'+(drag?' dropping':'')} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)}
          onDrop={e=>{e.preventDefault();setDrag(false);if(!busy)add([...e.dataTransfer.files].map(f=>window.forge?.path(f)||''))}}>
          <FolderPlus/><small>Перетащите файлы или папку. Исходные материалы останутся на месте.</small>
          {window.forge&&<div className="row">
            <Button icon={Files} disabled={busy} onClick={()=>run(async()=>add(await window.forge!.pick('files')))}>Файлы</Button>
            <Button icon={FolderOpen} disabled={busy} onClick={()=>run(async()=>add(await window.forge!.pick('folder')))}>Папка</Button>
          </div>}
        </div>
        <Field label="Пути к файлам и папкам" hint="Один путь на строку.">
          <textarea data-learn="guide-paths" className="mono" rows={3} disabled={busy} value={input} onChange={e=>setInput(e.target.value)}/>
        </Field>
        <Field label="Название проекта"><input maxLength={140} value={name} placeholder={title} disabled={busy} onChange={e=>setName(e.target.value)}/></Field>
        <Field label="Персональные данные и секреты"><select disabled={busy} value={privacy} onChange={e=>setPrivacy(e.target.value)}>
          <option value="mask">Скрыть в тексте</option><option value="drop">Отсеять документ</option><option value="flag">Отметить совпадения</option>
        </select></Field>
        {!chat&&<Field label="Деление текста"><select disabled={busy} value={split} onChange={e=>setSplit(e.target.value)}>
          <option value="document">Целые документы</option><option value="paragraph">Абзацы</option><option value="line">Строки</option>
        </select></Field>}
        <div className="row"><Button icon={ScanText} data-learn="guide-inspect" variant="primary" busy={busy} disabled={!paths.length||!title} onClick={inspect}>Проверить данные</Button></div>
      </Panel>
      <Panel title={chat?'Пример строки JSONL':'Пример текста TXT'} className="stack">
        <p>{chat?'Каждая строка — самостоятельный диалог. Подойдут и столбцы question и answer в CSV.':'Один документ или несколько независимых абзацев. Сохраните файл в UTF-8.'}</p>
        <pre>{chat?JSON.stringify({question:'Куда отправить заказ?',answer:'В пункт выдачи.'}):'Вечером поезд подошёл к мосту. За окном зажглись первые огни.'}</pre>
        <small>На проверку и тест отводится по 10 %. Для независимой оценки нужны разные документы. В маленькой выборке может не хватить примеров.</small>
        <small>Используйте материалы, на которые у вас есть права. Автоматический фильтр может пропустить личные сведения.</small>
      </Panel>
    </div>}
    {step===3&&preview&&<Panel title="Проверка перед обучением" className="stack">
      <Sample result={preview}/>
      {chat&&!ready&&<Notice tone="warn">В выборке нет диалогов. Проверьте столбцы question и answer или выберите продолжение текста.</Notice>}
      <div className="row">
        <Button data-learn="guide-settings" disabled={!ready} variant="primary" onClick={()=>advance(4)}>Подобрать настройки<ArrowRight/></Button>
        <Button onClick={()=>advance(2)}>Изменить источник</Button>
      </div>
    </Panel>}
    {step===4&&<Panel title={title} className="stack">
      <DeviceField value={device} onChange={selectDevice}/>
      <LanguageProfiles device={device} mode={mode} action={({preset,vocab_size,seconds,plan},disabled)=>
        <Button variant="primary" icon={Play} busy={busy} data-learn="guide-train" disabled={disabled || state.queue_paused}
          onClick={()=>run(async()=>{
            const chain=await api<Pipeline>('pipeline_new',{paths,name:title,prep,
              preset,vocab_size,seconds,train:plan.train,report:true,benchmark:false,guided:true})
            go('language','guided/'+chain.id)
          })}>Начать обучение</Button>}/>
      {state.queue_paused&&<Notice tone="warn">Очередь на паузе. Возобновите очередь перед запуском.</Notice>}
      {expert&&<p className="secondary">Для ручной настройки слоёв, оптимизатора и расписания используйте конструктор в разделе «Создание модели».</p>}
    </Panel>}
  </Page>
}

function CheckResult({train,model,onNext}:{train:Job,model:string,onNext:()=>void}){
  const {state,submit,go}=useStudio()
  const dataset=train.params.sources[0].id
  const chat=train.params.train.mode==='sft'
  const sample=useQuery<Dict>('documents',{dataset,filters:{split:'test'},limit:8})
  const [draft,setDraft]=useState<string>()
  // Persist the relationship in the ordinary queue. Prompts stay in the local
  // library and never go into the URL, browser history or session storage.
  const job=state.jobs.find(j=>j.kind==='generate'&&!j.params.chat&&j.params.model===model&&j.after.includes(train.id))
  const submitted=job?.params.prompt as string|undefined
  const {busy,error,run}=useAction()
  const row=sample.data?.items?.find((x:Dict)=>chat?x.kind==='chat':x.kind==='text')
  // Avoid testing the model with the first half of a BPE token, or splitting
  // a surrogate pair. Prefer a word boundary near the middle of short texts.
  const words:RegExpMatchArray[]=[...(row?.text||'').slice(0,140).matchAll(/\s+/gu)]
  const midpoint=Math.min(60,Math.floor((row?.text?.length||0)/2))
  const boundary=words.map(m=>m.index??0).filter(p=>p>0&&p<=(row?.text?.length||0)-2)
    .sort((a,b)=>Math.abs(a-midpoint)-Math.abs(b-midpoint))[0]
  const question=chat?row?.messages?.find((m:Dict)=>m.role==='user')?.content:boundary?row.text.slice(0,boundary):''
  const reference=chat?row?.messages?.find((m:Dict)=>m.role==='assistant')?.content:boundary?row.text.slice(boundary,boundary+160).trim():''
  const prompt=draft??submitted??question??''
  const send=()=>run(async()=>{
    await submit('generate',train.name.slice(0,135)+' · '+'Проверка',{
      model,checkpoint:'last',prompt:prompt.trim(),
      options:{temperature:0,seed:42,device:'cpu',threads:2,chat,max_tokens:chat?24:32},
    },{after:[train.id]})
  })
  return <div className="grid2">
    <Panel title={chat?'Проверьте ответ модели':'Проверьте продолжение'} className="stack">
      {sample.loading?<Loading/>:question?<small>Выбран пример из тестовой части. Его можно заменить своим.</small>:
        <Notice>Не найден подходящий тестовый пример. Введите собственный текст для проверки.</Notice>}
      {sample.error&&<Notice tone="warn">{sample.error}</Notice>}
      <Field label={chat?'Ваш вопрос':'Начало текста'}>
        <textarea maxLength={8000} data-learn="guide-question" value={prompt} onChange={e=>setDraft(e.target.value)}/>
      </Field>
      <div className="row">
        <Button data-learn="guide-send" variant="primary" onClick={send} disabled={!prompt.trim()||!!job&&active(job)||state.queue_paused} busy={busy}>Проверить на CPU</Button>
        <Button onClick={()=>go('chat',model+'/last')}>Открыть чат</Button>
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      {job&&job.status!=='completed'&&<JobProgress id={job.id}/>}
    </Panel>
    <Panel title="Результат проверки" className="stack">
      {job?.status==='completed'?<>
        <small>{submitted}</small><div className="sample-text" data-learn="guide-output">{job.result.text||'Модель завершила ответ без текста.'}</div>
        {/[\ufffd\u0000-\u0008\u000b\u000c\u000e-\u001f]/u.test(job.result.text||'')&&
          <Notice tone="warn">Модель выдала неполные символы. Попробуйте целые слова в запросе, проверьте кодировку и добавьте больше примеров.</Notice>}
        {reference&&submitted&&submitted===question?.trim()&&<>
          <h3>Эталон из тестовой части</h3><div className="sample-text">{reference}</div>
          <small>{chat&&job.result.text?.trim()===reference.trim()?'Текст совпал с эталоном.':'Сравните смысл и полноту ответа с примером.'}</small>
        </>}
        <small>Один ответ не показывает качество модели на других данных.</small>
      </>:<p className="secondary">После проверки здесь появится ответ. Обученная версия уже сохранена в библиотеке.</p>}
      <div className="row"><Button data-learn="guide-save" onClick={onNext}>Перейти к экспорту<ArrowRight/></Button></div>
    </Panel>
  </div>
}

export function GuidedRun({id}:{id:string}){
  const {state,go,submit}=useStudio()
  const [step,advance]=useState(5)
  const [finished,finish]=useState(false)
  const {busy,error,run}=useAction()
  const query=useQuery<{items:Pipeline[]}>('pipeline_list',{},step===5&&!finished?1200:0)
  const chain=query.data?.items.find(i=>i.id===id)
  useEffect(()=>{finish(chain?.status==='completed'||chain?.status==='stopped')},[chain?.status])
  const train=state.jobs.find(j=>j.id===chain?.steps.find(s=>s.kind==='train')?.id)
  const estimate=useQuery<Dict>('estimate',train?{config:train.params.config,train:train.params.train}:null)
  const model=train?.result.item_id
  const job=state.jobs.find(j=>j.kind==='export_model'&&j.params.model===model&&train&&j.after.includes(train.id))
  useStage(step)
  const exportModel=()=>run(async()=>{
    if(!model || !train)return
    await submit('export_model',train.name.slice(0,140)+' · '+'Экспорт',
      {model,checkpoint:'last',merge:false,format:'forge',precision:'fp32'},{after:[train.id]})
  })
  const info=chain&&<div className="stack">
    <Readings rows={chain.steps.map(s=>[s.kind==='prepare'?'Подготовка данных':s.kind==='train_tokenizer'?'Словарь':s.kind==='train'?'Обучение':'Отчёт',
      s.status==='pending'?'Ожидание':statusText[s.status]])}/>
    {train&&<Readings rows={[
      ['Параметры модели',num(estimate.data?.parameters)],['Шаг',num(train.latest?.step||train.result?.step||0)],
      ['Ошибка на проверке',train.latest?.val_loss!=null||train.result.metrics?.val_loss!=null?num(train.latest?.val_loss??train.result.metrics?.val_loss,5):'—'],
    ]}/>}
    <div className="row">
      <Button onClick={()=>go('queue','chain/'+id)}>Открыть цепочку</Button>
      {train&&<Button onClick={()=>go('train',train.id)}>Обучение и точки</Button>}
      {chain.status==='paused'&&train?.status==='completed'&&!chain.report&&
        <Button busy={busy} onClick={()=>run(async()=>{
          await api('pipeline_control',{id,action:'resume'})
          query.reload()
        })}>Завершить отчёт</Button>}
      {chain.report&&<Reveal path={chain.report} label="Показать отчёт"/>}
    </div>
  </div>
  return <Page className="guide-run" title={chain?.name||'Своя языковая модель'} actions={<>
    {step>5&&<Button icon={ArrowLeft} onClick={()=>advance(step-1)}>Назад</Button>}
    <Button onClick={()=>go('language')}>К обзору</Button>
  </>}>
    <Steps step={step}/>
    {query.loading&&<Loading/>}
    {(query.error||chain?.message||error)&&<Notice tone="warn">{query.error||error||
      (chain?.status==='paused'&&train?.status==='completed'?'Обучение завершено. Цепочка на паузе, отчёт ещё не создан.':chain?.message)}</Notice>}
    {!query.loading&&!chain&&<Notice tone="warn">Эксперимент отсутствует в текущей библиотеке.</Notice>}
    {step===5&&chain&&(train?<TrainingMonitor job={train} preview={info} onTest={()=>advance(6)}/>:
      <Panel title="Ход эксперимента">{info}</Panel>)}
    {step===6&&model&&train&&<CheckResult train={train} model={model} onNext={()=>advance(7)}/>}
    {step===7&&model&&<Panel title="Модель сохранена" className="stack">
      <p>В библиотеке останутся контрольные точки. Для переноса создайте копию с весами Safetensors, параметрами сети и токенизатором.</p>
      <div className="row">
        <Button data-learn="guide-export" variant="primary" icon={Save} busy={busy} disabled={!!job&&active(job)} onClick={exportModel}>Экспортировать Forge</Button>
        <Button onClick={()=>go('models',model)}>Открыть модель</Button>
        <Button onClick={()=>go('test',model)}>Сравнить ответы</Button>
      </div>
      {job?.status==='completed'&&job.result.verified&&<p className="positive"><CheckCircle2/> Комплект проверен</p>}
      {job&&<JobProgress id={job.id}/>}
    </Panel>}
  </Page>
}
