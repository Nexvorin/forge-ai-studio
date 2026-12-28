import { useState } from 'react'
import { ArrowRight, Box, Boxes, CheckCircle2, ChevronRight, Cpu, Database, Download, Ellipsis, FolderInput, GraduationCap, Layers, MessageSquare, Network, Package, Pause, Play, Plus } from 'lucide-react'
import { Intro, StarterRun } from '../Starter'
import { GuidedRun } from '../reforge/GuidedLanguage'
import Chart from '../Chart'
import { active, byKind, bytes, dateTime, deviceName, itemRoute, num, shortNum, statusText, units, useStudio, type Job } from '../studio'
import { availableRuns, nativeRun, runKey, runStage, RunChart, RunSummary, useHistory } from '../runs'
import { Button, Loading, Meter, Modal, Notice, Page, Panel, Status, TabBar } from '../ui'
import '../home.css'

function Machine() {
  const {state:{hardware:h,root},go} = useStudio()
  const [details,setDetails]=useState(false)
  const gpu=h.gpus[0]
  const disk=h.disks.find(d=>root.toLowerCase().startsWith(d.path.toLowerCase()))||h.disks[0]
  const memory=(used:number|null,total:number|null)=> total && used!=null
    ? num(used/2**30,1)+' / '+num(total/2**30,1)+' ГиБ' : 'Нет данных'
  return <section className="panel machine">
    <button className="split" onClick={()=>setDetails(true)} title="Все датчики">
      <h2>Оборудование</h2><span className="hardware-state"><i className={gpu && !gpu.training_blocked?'live-dot':'cpu-dot'}/>{gpu && !gpu.training_blocked?'CUDA':'CPU'}</span>
    </button>
    {gpu ? <button className="device-card" onClick={()=>go('hardware')}>
      <Cpu/><span><strong title={gpu.name}>{gpu.name.replace(/^NVIDIA (GeForce )?/,'')}</strong>
      <span>Видеопамять　{memory(gpu.used,gpu.total)}</span>
      <Meter value={gpu.total && gpu.used!=null ? gpu.used/gpu.total:null} label="Видеопамять"/></span>
    </button> : <small>Доступных устройств CUDA нет. Для первого эксперимента достаточно процессора.</small>}
    <button className="device-card" onClick={()=>go('hardware')}>
      <Cpu/><span><strong title={h.cpu.name}>{h.cpu.name.replace(/^AMD /,'').replace(/ \d+-Core Processor.*/,'')}</strong>
      <span>Загрузка CPU　{units(h.cpu.util,'%')}</span>
      <span>ОЗУ　{memory(h.ram.used,h.ram.total)}</span>
      <Meter value={h.ram.total?h.ram.used/h.ram.total:null} label="Память" tone="good"/></span>
    </button>
    {details && <Modal title="Рабочая станция" onClose={()=>setDetails(false)}>
      {gpu && <p>{gpu.name} · {units(gpu.util,'%')} · {units(gpu.temp,'°C')} · {units(gpu.power,'Вт')}</p>}
      <p>{h.cpu.name} · {units(h.cpu.util,'%')}</p>
      {disk && <Button onClick={()=>go('storage')}>Диск {disk.path} · {bytes(disk.used)} / {bytes(disk.total)} · Свободно {bytes(disk.free)}</Button>}
      <small>Показания на {dateTime(h.time,true)}</small>
      <Button onClick={()=>go('hardware')}>Все датчики<ArrowRight/></Button>
    </Modal>}
  </section>
}

function FirstSteps() {
  const { state, go } = useStudio()
  const datasets = byKind(state.items, 'dataset')
  const tokenizers = byKind(state.items, 'tokenizer')
  const models = byKind(state.items, 'model')
  const steps = [
    { title: 'Добавить тексты и диалоги', action: () => go('prepare'), icon: FolderInput, done: Boolean(datasets.length), detail: 'Файлы и папки останутся на месте. Сначала проверьте выборку.' },
    { title: 'Создать токенизатор', action: () => go('tokenizers', datasets[0]?.id), icon: Database, done: Boolean(tokenizers.length), detail: 'Настройте словарь и проверьте разбиение текста.' },
    { title: 'Собрать модель', action: () => go('create'), icon: Network, done: Boolean(models.length), detail: 'Подберите архитектуру и оцените объём памяти.' },
  ]
  return <div className="first-steps panel">
    <div><h2>Свои данные</h2><p className="secondary">Соберите собственную модель или импортируйте готовые веса.</p></div>
    {steps.map(({ title, icon: Icon, action, done, detail }) =>
      <button key={title} onClick={action}><Icon/><span>{title}<small>{detail}</small></span>{done ? <span className="positive">Готово</span> : <ArrowRight/>}</button>)}
    <button onClick={()=>go('models')}><Boxes/><span>Импортировать модель<small>Готовые веса, каталог Transformers или локальный GGUF.</small></span><ArrowRight/></button>
  </div>
}

function Recent({ tasks }: { tasks: Job[] }) {
  const { state, go } = useStudio()
  type Group = 'jobs' | 'models' | 'datasets'
  const [section, setSection] = useState<Group>('jobs')
  const runs = state.jobs.filter(job => job.kind === 'train' || job.kind === 'benchmark')
  const jobs = tasks.length ? tasks : runs.length ? runs : state.jobs
  const list = section === 'jobs' ? jobs : byKind(state.items, section === 'models' ? 'model' : 'dataset')
  const destination = section === 'jobs' ? (tasks.length || !runs.length ? 'queue' : 'experiments') : section
  return <Panel className="recent" title="Недавние проекты" actions={<Button variant="ghost" className="link" onClick={() => go(destination)}>Все<ArrowRight/></Button>}>
    <TabBar<Group> value={section} onChange={setSection} label="Последние объекты" tabs={[
      ['jobs', tasks.length ? 'Задачи' : runs.length ? 'Эксперименты' : 'Задачи'], ['models', 'Модели'], ['datasets', 'Датасеты'],
    ]}/>
    {list.length ? <div className="recent-list">{list.slice(0, 4).map(entry => {
      const job = 'status' in entry
      const Icon = job ? Box : entry.kind === 'model' ? Layers : Database
      return <button key={entry.id} onClick={() => go(job ? entry.kind === 'train' ? 'train' : 'queue' : itemRoute[entry.kind], entry.id)}>
        <Icon/>
        <span className="truncate" title={entry.name}>{entry.name}</span>
        <span className="recent-info">{job ? deviceName(entry.device) : entry.kind === 'model' ? shortNum(entry.meta.parameters) + ' параметров' : num(entry.meta.count) + ' док.'}</span>
        {job ? <Status value={entry.status}/> : <small>{dateTime(entry.updated)}</small>}
      </button>
    })}</div> :
      <div className="recent-empty">{section === 'jobs' ? 'Нет задач Forge' : section === 'models' ? 'Моделей пока нет' : 'Нет подготовленных данных'}
        <Button variant="ghost" className="link" onClick={() => go(section === 'jobs' ? 'create' : section === 'datasets' ? 'prepare' : 'models')}>
          {section === 'jobs' ? 'Создать модель' : section === 'models' ? 'Импортировать модель' : 'Добавить данные'}<ArrowRight/>
        </Button>
      </div>}
  </Panel>
}

export default function Language() {
  const { state, go, target } = useStudio()
  const runs = availableRuns(state.jobs, state.external)
  const selected = runs[0]
  const native = selected && nativeRun(selected)
  const { data, error, loading } = useHistory(native ? selected : undefined, 900)
  const tasks = state.jobs.filter(active)
  const observed = state.external?.status === 'running'
  const blocked = state.hardware.gpu_blocked
  const pending = state.jobs.find(j => j.status === 'interrupted' || j.status === 'paused')
  const demo = target.startsWith('demo/') ? target.slice(5) : ''
  const intro = !demo && (target === 'demo' || !selected && !state.items.some(i=>i.kind==='model' && !i.meta.draft))
  const [details,setDetails]=useState(false)
  const metric=selected?.latest||{}
  const rows=selected ? native ? data?.metrics||[] : selected.history : []
  const params=selected && (native ? selected.params.parameters ?? selected.result.parameters ??
    state.items.find(i=>i.kind==='model' && i.meta.job_id===selected.id)?.meta.parameters : selected.parameters)
  const done=selected?.status==='completed'
  const chatModel=native && done ? selected.result.item_id || state.items.find(i=>i.kind==='model' && i.meta.job_id===selected.id)?.id : null
  const tutorial=()=>{
    if (!intro) return go('home','demo')
    const info=document.querySelector<HTMLDetailsElement>('.starter-details')
    if (info) { info.open=true; info.querySelector('summary')?.focus(); info.scrollIntoView({block:'center'}) }
  }
  const StatusIcon=done?CheckCircle2:selected?.status==='paused'?Pause:undefined
  const empty=!state.items.length && !state.jobs.length && !selected
  if(target.startsWith('guided/'))return <GuidedRun id={target.slice(7)} key={target}/>
  return <Page title="Языковые модели" className="home-page" actions={<>
    {(target==='demo'||demo) && <Button variant="ghost" onClick={()=>go('language')}>К обзору</Button>}
    <Button icon={Download} onClick={()=>go('models','import')}>Импорт</Button>
    <Button icon={Plus} data-learn="new-language" variant="primary"
      onClick={()=>state.settings.expert?go('create'):go('prepare','guided')}>{state.settings.expert?'Создать модель':'Обучить на своих данных'}</Button>
  </>}>
    {state.queue_paused && <Notice tone="warn">Запуск задач на паузе. <button className="text-link" onClick={()=>go('queue')}>Перейти в очередь</button></Notice>}
    {demo ? <StarterRun id={demo}/> :
    <div className="overview-grid">
      <div className="overview-main">
        {intro ? <Intro/> : selected && <section className="panel overview-run">
          <div className="hero-visual" aria-hidden="true"/>
          <div className="hero-copy">
            <span className={'hero-status '+selected.status}>{StatusIcon && <StatusIcon/>}{statusText[selected.status]}</span>
            <h2 title={selected.name}>{selected.name}</h2>
            <p>{native ? runStage(selected) : 'Внешний процесс · только чтение'}{params!=null && <> · {shortNum(params)} параметров</>}</p>
            <div className="row">
              {native && ['paused','stopped','interrupted'].includes(selected.status) ?
                <Button variant="primary" icon={Play} onClick={()=>setDetails(true)}>Продолжить обучение</Button> :
                !native && done && selected.available ?
                <Button icon={FolderInput} variant="primary" onClick={()=>go('models','myai')}>Открыть импорт</Button> :
                <Button variant="primary" icon={chatModel?MessageSquare:Network} onClick={()=>chatModel?go('chat',chatModel+'/last'):go('train',runKey(selected))}>{chatModel?'Открыть чат':'Открыть обучение'}</Button>}
              <Button icon={Ellipsis} title="Подробнее" onClick={()=>setDetails(true)}/>
            </div>
          </div>
          <dl className="hero-metrics">
            <div><dt>Шаг</dt><dd>{num(metric.step)}{metric.steps!=null && <span> / {num(metric.steps)}</span>}</dd></div>
            <div><dt>Loss</dt><dd>{num(metric.loss,4)}</dd></div>
            <div><dt>Токены</dt><dd title={num(metric.tokens)}>{shortNum(metric.tokens)}</dd></div>
          </dl>
          {error && <Notice tone="error">{error}</Notice>}
          {loading && !rows.length ? <Loading text="Запрашиваем историю обучения"/> :
            <Chart key={runKey(selected)} title="Loss" data={rows} series={[{key:'loss',name:'Loss'}]}/>}
          {details && <Modal title="Обучение" onClose={()=>setDetails(false)} className="run-detail">
            <RunSummary run={selected} details/>
            <RunChart run={selected} rows={rows} detailed/>
            <Button onClick={()=>go('train',runKey(selected))}>Подробнее<ArrowRight/></Button>
          </Modal>}
        </section>}
        {(!selected || intro) && <FirstSteps/>}
        {!empty && <Recent tasks={tasks}/>}
      </div>
      <div className="overview-side">
        <Machine/>
        <section className="panel quick-actions">
          <h2>Быстрые действия</h2>
          <button onClick={()=>go('prepare')}><Database/>Добавить данные<ChevronRight/></button>
          <button onClick={()=>go('tune')}><GraduationCap/>Дообучить модель<ChevronRight/></button>
          <button onClick={()=>go('chat')}><MessageSquare/>Открыть чат<ChevronRight/></button>
        </section>
        <button className="panel example-link" onClick={tutorial}
          title="Первое обучение">
          <span><Package/></span><span><strong>Сортировка посылок</strong><small>Учебный пример <ArrowRight/></small></span>
        </button>
      {(pending || blocked || observed) && <section className="home-actions">
        <h2>{observed || blocked || pending ? 'Обратите внимание' : 'Следующий шаг'}</h2>
        {observed || blocked ? <p>{observed ? 'MyAI обучается вне студии. Для экспериментов Forge сейчас доступен CPU.' : blocked}</p> :
          pending ? <p>Можно продолжить «{pending.name}» с сохранённого состояния.</p> :
          state.items.some(i => i.kind === 'model' && !i.meta.draft) ?
            <p>Сравните ответы двух версий модели на одинаковый запрос.</p> :
            <p>Проверьте состав корпуса до запуска обучения.</p>}
        {pending && <Button className="link" variant="ghost" onClick={() => go('queue', pending.id)}>К задаче<ArrowRight/></Button>}
        {native && state.external && runs.includes(state.external) && <Button className="link" variant="ghost" onClick={() => go('train','myai')}>MyAI · {statusText[state.external.status]}<ArrowRight/></Button>}
        {(observed || blocked) ? <Button className="link" variant="ghost" onClick={() => go('hardware')}>Состояние оборудования<ArrowRight/></Button> :
          !pending && (state.items.some(i => i.kind === 'model' && !i.meta.draft) ?
            <Button className="link" variant="ghost" onClick={() => go('test')}>Перейти к сравнению<ArrowRight/></Button> :
            <Button className="link" variant="ghost" onClick={() => go('prepare')}>Подготовить корпус<ArrowRight/></Button>)}
      </section>}
      </div>
    </div>}
  </Page>
}
