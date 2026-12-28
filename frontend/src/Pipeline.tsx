import { useState } from 'react'
import { ArrowRight, CalendarClock, ChevronRight, FileCheck2, ListChecks, Pause, Play, Plus, Square } from 'lucide-react'
import { api, byKind, bytes, dateTime, deviceName, duration, kindText, num, units, useAction, useQuery, useStudio, type Dict, type Job, type Schedule } from './studio'
import { Button, Empty, Field, ItemField, Loading, Meter, Modal, Notice, NumberField, Panel, Reveal, Status, Toggle } from './ui'
import { blocked, DeviceField, eligible } from './modelTools'
import { cautions } from './ResourcePlan'
import { ScheduleFields } from './runs'
import './pipeline.css'

type Step = {kind:string,id:string|null,status:Job['status']|'pending'}
export type Pipeline = {
  id:string,name:string,status:'active'|'paused'|'failed'|'stopped'|'completed',message?:string,steps:Step[],
  source?:string,priority:number,device?:string,run_at?:number,seconds?:number,created:number,report?:string,guided?:boolean,
}
type Origin = { name?:string, job?:Job, training?:Dict, paths?:string[], prep?:Dict, schedule?:Schedule }
const labels: Record<string,string> = { ...kindText, prepare:'Подготовка', train_tokenizer:'Токенизатор', benchmark:'Замер', evaluate:'Проверка', report:'Отчёт' }
const status = (chain:Pipeline) => chain.status === 'active' ? 'running' : chain.status
const count = (chain:Pipeline) => chain.steps.filter(step => step.status === 'completed').length
function stageSummary(job:Job) {
  if (job.status !== 'completed') return job.error || job.stage || job.name
  const result = job.result
  switch (job.kind) {
    case 'download': return 'Файлов · ' + num(result.files?.length) + ' · ' + bytes(result.bytes)
    case 'prepare':
    case 'revise': return 'Документов · ' + num(result.count) + '. Для обучения · ' + num(result.train)
    case 'train_tokenizer': return 'Размер словаря · ' + num(result.vocab_size)
    case 'benchmark': return units(result.tps,'ток/с') + ' · микропакет ' + num(result.batch_size)
    case 'train': return 'Шаг ' + num(result.step) + ' · токенов ' + num(result.tokens) + ' · ' + duration(result.elapsed)
    case 'evaluate': return 'Вопросов · ' + num(result.total) + (result.checked ? '. Точное совпадение · ' + units(result.exact*100,'%',1) : '')
    default: return job.name
  }
}
export function canContinue(job:Job) {
  if (job.kind === 'download') return job.params.source?.provider !== 'models'
  if (job.kind === 'benchmark') return !job.params.distill_id
  return ['prepare','revise','train_tokenizer','train'].includes(job.kind)
}

export function PipelineDialog({ origin={},close }: { origin?:Origin,close:()=>void }) {
  const { state,go } = useStudio()
  const { busy,error,run } = useAction()
  const { settings,hardware } = state
  const datasets = state.items.filter(eligible)
  const jobs = state.jobs.filter(canContinue)
  const [source,setSource] = useState(origin.training ? 'training' : origin.paths ? 'paths' : origin.job || !datasets.length ? 'job' : 'dataset')
  const [id,setId] = useState(origin.job?.id || jobs[0]?.id || '')
  const [dataset,setDataset] = useState(datasets[0]?.id || '')
  const job = source === 'job' ? jobs.find(j => j.id === id) : undefined
  const terminal = job?.kind === 'train'
  const benchmarked = job?.kind === 'benchmark'
  const direct = terminal || benchmarked || !!origin.training
  const newTokenizer = !direct && job?.kind !== 'train_tokenizer'
  const prep = !!origin.paths || job?.kind === 'download'
  const frozen = origin.training || (benchmarked ? job!.params : undefined)
  const [name,setName] = useState((origin.name || (origin.job ? origin.job.name + ' · продолжение' : 'Новый эксперимент')).slice(0,155))
  const [preset,setPreset] = useState('tiny')
  const [vocab,setVocab] = useState(4096)
  const [device,setDevice] = useState(settings.device || 'cpu')
  const [seconds,setSeconds] = useState(frozen?.train.max_seconds || 3600)
  const [threads,setThreads] = useState(settings.threads || 1)
  const [steps,setSteps] = useState(100)
  const [batch,setBatch] = useState(2)
  const [mode,setMode] = useState('pretrain')
  const [autoBatch,setAutoBatch] = useState(false)
  const [benchmark,setBenchmark] = useState(true)
  const [report,setReport] = useState(true)
  const [suite,setSuite] = useState('')
  const [maxTokens,setMaxTokens] = useState(64)
  const [schedule,setSchedule] = useState<Schedule>(origin.schedule || {})
  const hasSuite = byKind(state.items,'suite').length > 0
  const training = frozen?.train || {device,threads,mode,steps,batch_size:batch,precision:device === 'cpu' ? 'fp32' : 'bf16'}
  const actualDevice = training.device
  const reason = terminal ? null : blocked(actualDevice,hardware)
  const dictionary = job && state.items.find(d => d.id === job.result?.item_id && d.kind === 'tokenizer')
  const vocab_size = newTokenizer ? vocab : dictionary?.meta.vocab_size || 4096
  const variants = useQuery<Dict>('presets', !direct && vocab_size >= 262 && vocab_size <= 262144 ? {vocab_size} : null,0,200)
  const config = frozen?.config || variants.data?.[preset]
  const estimate = useQuery<Dict>('estimate', !terminal && config ? {config,train:training} : null,0,200)
  const plan = estimate.data
  const flags = plan ? cautions(plan,hardware,{...settings,...frozen?.limits},state.root) : []
  const measure = !terminal && !benchmarked && benchmark
  const order = [
    job?.kind, prep && 'prepare',newTokenizer && 'train_tokenizer',measure && 'benchmark',!terminal && 'train',
    suite && 'evaluate',report && 'report',
  ].filter(Boolean) as string[]
  const input = origin.paths ? {paths:origin.paths,prep:origin.prep} : origin.training ? {training:origin.training} :
    source === 'job' ? {job:id} : {dataset}
  const sourceMissing = source === 'dataset' ? !dataset : source === 'job' && !job
  const invalid = !name.trim() || sourceMissing || !!reason || (terminal ? (!report && !suite) :
    !plan || (flags.length > 0 && !(measure && autoBatch)))
  const start = () => run(async () => {
    const chain = await api<Pipeline>('pipeline_new',{
      ...input, name:name.trim(), report,
      ...(!terminal && {seconds,benchmark:measure,auto_batch:measure && autoBatch}),
      ...(!direct && {preset,train:training,...(newTokenizer && {vocab_size:vocab})}),
      ...(suite && {suite,max_tokens:maxTokens}),
      ...(!terminal || suite ? schedule : {}),
    })
    close()
    go('queue','chain/' + chain.id)
  })
  return <Modal className="wide" title="Новая цепочка" onClose={close} actions={
    <Button form="pipeline" type="submit" variant="primary" icon={ListChecks} disabled={invalid} busy={busy}>Добавить цепочку в очередь</Button>
  }>
    <form className="stack" id="pipeline" onSubmit={e => { e.preventDefault(); if (!invalid) start() }}>
      <ol className="pipeline-sequence" aria-label="Этапы цепочки">{order.map((kind,i) => <li key={kind}>
        {i > 0 && <ChevronRight/>}{labels[kind]}
      </li>)}</ol>
      <div className="grid2">
        <Field label="Название цепочки"><input required maxLength={155} value={name} onChange={e => setName(e.target.value)}/></Field>
        {origin.paths ? <p className="secondary">Выбрано путей · {num(origin.paths.length)}. Настройки обработки взяты из предпросмотра.</p> :
          origin.training ? <p className="secondary">Архитектура, данные и ограничения взяты из конструктора.</p> :
          origin.job ? <p className="secondary">Исходная задача · {origin.job.name}</p> :
          <Field label="Начать с"><select value={source} onChange={e => setSource(e.target.value)}>
            <option value="dataset">Готовый датасет</option><option value="job">Продолжить после задачи</option>
          </select></Field>}
        {source === 'dataset' && <ItemField kind="dataset" label="Датасет для обучения" filter={eligible} value={dataset} onChange={setDataset}/>}
        {source === 'job' && !origin.job && <Field label="Исходная задача"><select value={id} onChange={e => setId(e.target.value)}>
          {jobs.map(entry => <option key={entry.id} value={entry.id}>{labels[entry.kind]} · {entry.name}</option>)}
        </select></Field>}
        {newTokenizer && <NumberField label="Словарь BPE на байтах" min={262} max={262144} value={vocab} onChange={setVocab}
          hint="Предельный размер. Архитектура будет пересчитана по фактическому словарю."/>}
      </div>
      {sourceMissing && <Notice>Откройте файлы в разделе <button type="button" className="text-link" onClick={() => go('prepare')}>«Обработка данных»</button> или выберите подготовленный набор.</Notice>}
      {job && <small>Исходная задача сохранится. Дальнейшие шаги начнутся после её успешного завершения.</small>}
      {job?.kind === 'download' && <Notice>Обработка использует только выбранные при загрузке файлы и стандартную очистку. Чтобы проверить образцы до запуска обучения, откройте готовую загрузку в обработке данных.</Notice>}
      {!terminal && <>
        <hr/>
        <h3>Обучение и проверка ресурсов</h3>
        {!direct && <>
          <div className="grid3">
            <Field label="Архитектура"><select value={preset} onChange={e => setPreset(e.target.value)}>
              {Object.keys(variants.data || variants.previous || {tiny:{}}).map(key => <option key={key} value={key}>
                {key === 'tiny' ? 'Минимальная' : 'Около ' + key.replace('M',' млн').replace('B',' млрд')}
              </option>)}
            </select></Field>
            <Field label="Цель"><select value={mode} onChange={e => setMode(e.target.value)}>
              <option value="pretrain">Все токены</option><option value="sft">Ответы · SFT</option>
            </select></Field>
            <DeviceField value={device} onChange={setDevice}/>
            <NumberField label="Шаги" min={1} max={1e9} value={steps} onChange={setSteps}/>
            <NumberField label="Микропакет" min={1} max={65536} value={batch} onChange={setBatch}/>
            <NumberField label="Потоки CPU" min={1} max={Math.min(256,hardware.cpu.threads || 256)} value={threads} onChange={setThreads}/>
          </div>
          {mode === 'sft' && <small>В исходных данных нужны диалоги с ответами ассистента.</small>}
        </>}
        <div className="grid2">
          <NumberField label="Лимит обучения, с" min={1} max={315360000} value={seconds} onChange={setSeconds}
            hint="Подготовка, замер и тестирование занимают дополнительное время."/>
          <div className="stack tight">
            <strong>{deviceName(actualDevice)} · до {num(training.steps)} шагов · до {duration(seconds)}</strong>
            {plan && <small>Ориентировочно {num(plan.parameters)} параметров. RAM · {bytes(plan.ram_bytes)}.
              {plan.vram_bytes ? ' VRAM · ' + bytes(plan.vram_bytes) + '.' : ''} Диск · {bytes(plan.disk_bytes)}.</small>}
          </div>
        </div>
        {benchmarked ? <small>Будет использован микропакет из результата выбранного замера.</small> : <>
          <Toggle checked={benchmark} onChange={setBenchmark}>Выполнить быстрый замер перед обучением</Toggle>
          {benchmark && <Toggle checked={autoBatch} onChange={setAutoBatch}>Подобрать микропакет при замере и применить его в обучении</Toggle>}
        </>}
        {reason && <Notice tone="warn">{reason}</Notice>}
        {flags.map(flag => <Notice key={flag} tone="warn">{flag}</Notice>)}
        {(estimate.error || variants.error) && <Notice tone="error">{estimate.error || variants.error}</Notice>}
      </>}
      <hr/>
      <h3>После обучения</h3>
      <div className="grid2">
        <ItemField kind="suite" label="Проверочные задания" optional="Без дополнительной проверки" value={suite} onChange={setSuite}
          hint={hasSuite ? 'Проверка на CPU по последней контрольной точке.' : 'Сохраните набор вопросов в разделе «Тестирование».'}/>
        {suite && <NumberField label="Токенов на ответ" min={1} max={4096} value={maxTokens} onChange={setMaxTokens}/>}
      </div>
      <Toggle checked={report} onChange={setReport}>Сохранить сводный отчёт HTML</Toggle>
      {terminal && !report && !suite && <Notice tone="warn">Выберите проверочные задания или отчёт.</Notice>}
      {(!terminal || suite) && <details className="fold"><summary>Время, приоритет и зависимости</summary>
        <ScheduleFields value={schedule} set={setSchedule} current={job?.id}/>
      </details>}
      <small>При ошибке следующие шаги будут ждать вашего решения. Остановка цепочки и остановка уже созданной задачи выполняются отдельно.</small>
      {error && <Notice tone="error">{error}</Notice>}
    </form>
  </Modal>
}

export function Pipelines({selected}:{selected:string}) {
  const {state,go} = useStudio()
  const {busy,error,run} = useAction()
  const {data,error:loadError,loading,reload} = useQuery<{items:Pipeline[]}>('pipeline_list',{},2400)
  const [choice,setChoice] = useState(selected)
  const [stop,setStop] = useState(false)
  const chains = data?.items || []
  const chain = chains.find(c => c.id === choice) || chains[0]
  if (loading) return <Loading text="Запрашиваем состояние цепочек"/>
  if (loadError) return <Notice tone="error">{loadError}</Notice>
  if (!chain) return <Panel><Empty icon={ListChecks} title="Нет цепочек">
    Выберите готовый датасет или продолжите после загрузки, обработки, замера либо обучения. Из конструктора можно перенести свою архитектуру.
  </Empty></Panel>
  const control = (action:string) => run(async () => {
    await api('pipeline_control',{id:chain.id,action})
    setStop(false)
    reload()
  })
  const completed = count(chain)
  const trained = chain.steps.find(s => s.kind === 'train' && s.id && s.status === 'completed')
  const tested = chain.steps.find(s => s.kind === 'evaluate' && s.id && s.status === 'completed')
  return <div className="records">
    <div className="record-list">{chains.map(c => <button key={c.id} type="button" className="record-entry" aria-pressed={c.id === chain.id}
      onClick={() => setChoice(c.id)}>
      <span className="split"><strong>{c.name}</strong><Status value={status(c)}/></span>
      <span className="split small muted"><span>{count(c)} из {c.steps.length}</span>{dateTime(c.created)}</span>
    </button>)}</div>
    <Panel title={chain.name} actions={<Status value={status(chain)}/>}>
      <div className="stack">
        <div className="split">
          <span>Завершено · {completed} из {chain.steps.length}</span>
          <small>Приоритет · {num(chain.priority)}{chain.device && ' · ' + deviceName(chain.device)}
            {chain.seconds && ' · обучение до ' + duration(chain.seconds)}</small>
        </div>
        <Meter label="Прогресс цепочки" value={completed/chain.steps.length}/>
        {chain.run_at && <span className="row small"><CalendarClock/>Старт не раньше {dateTime(chain.run_at)}</span>}
        {chain.message && <Notice tone="warn">{chain.message}</Notice>}
        <ol className="pipeline-steps">{chain.steps.map((step,i) => {
          const task = state.jobs.find(job => job.id === step.id)
          return <li key={step.kind}>
            <span className="step-number" aria-hidden="true">{step.status === 'completed' ? <FileCheck2/> : i+1}</span>
            <div className="grow"><strong title={task?.name}>{labels[step.kind]}</strong>
              {task && <small>{stageSummary(task)}</small>}
              {task && task.status === 'running' && <Meter value={task.progress} label={task.name}/>}
            </div>
            {step.status === 'pending' ? <small>{chain.status === 'stopped' ? 'Отменено' : 'Ожидает'}</small> : <Status value={step.status}/>}
            {step.id && <Button icon={ArrowRight} variant="ghost" title={'Задача · ' + labels[step.kind]} onClick={() => go('queue',step.id!)}/>}
          </li>
        })}</ol>
        {chain.report && <div className="row"><small className="grow mono">{chain.report}</small><Reveal path={chain.report} label="Показать отчёт"/></div>}
        {chain.guided && <Button onClick={()=>go('language','guided/'+chain.id)}>Открыть пошаговый проект</Button>}
        {trained && <div className="row">
          <Button onClick={() => go('train',trained.id!)}>Обучение и точки</Button>
          {tested && <Button onClick={() => go('test',tested.id!)}>Проверочные ответы</Button>}
        </div>}
        {!['completed','stopped'].includes(chain.status) && <>
          <small>Управление цепочкой влияет на следующие шаги. Уже созданной задачей можно управлять из её карточки.</small>
          <div className="row">
            {chain.status === 'active' ? <Button busy={busy} icon={Pause} onClick={() => control('pause')}>Приостановить цепочку</Button> :
              <Button busy={busy} icon={Play} variant="primary" onClick={() => control('resume')}>Продолжить цепочку</Button>}
            <Button icon={Square} variant="danger" disabled={busy} onClick={() => setStop(true)}>Отменить следующие шаги</Button>
          </div>
        </>}
        {error && <Notice tone="error">{error}</Notice>}
      </div>
    </Panel>
    {stop && <Modal title="Отменить следующие шаги?" onClose={() => setStop(false)} actions={<>
      <Button onClick={() => setStop(false)}>Вернуться</Button>
      <Button variant="danger" busy={busy} onClick={() => control('stop')}>Отменить шаги</Button>
    </>}><p>Новые задачи в цепочке «{chain.name}» больше не появятся. Уже созданные задачи и их результаты сохранятся.</p></Modal>}
  </div>
}

export function ChainButton({job}:{job?:Job}) {
  const [show,setShow] = useState(false)
  if (job && !canContinue(job)) return null
  return <>
    <Button icon={Plus} onClick={() => setShow(true)}>{job ? 'Продолжить цепочкой' : 'Новая цепочка'}</Button>
    {show && <PipelineDialog origin={{job}} close={() => setShow(false)}/>}
  </>
}
