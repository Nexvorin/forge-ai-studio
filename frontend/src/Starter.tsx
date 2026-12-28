import { ArrowRight, Check, Circle, CircleAlert, LoaderCircle, Play, RotateCw, Workflow } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api, bytes, duration, num, useAction, useQuery, useStudio, type Dict } from './studio'
import { Button, Loading, Notice, Panel, Reveal } from './ui'
import { RunChart, RunSummary, useHistory } from './runs'
import { cautions } from './ResourcePlan'
import type { Pipeline } from './Pipeline'
import './starter.css'

const vocab_size = 768
const training = {
  mode:'sft', device:'cpu', precision:'fp32', whole_examples:true,
  steps:300, batch_size:4, accumulation:1, lr:.003, warmup_steps:10,
  log_interval:5, eval_interval:50, eval_batches:4, save_interval:150, keep:3, seed:42,
}
type Demo = {path:string,name:string,language:string,count:number}
const stages: Record<string,string> = {
  prepare:'Подготовка диалогов', train_tokenizer:'Создание словаря', train:'Обучение', report:'Отчёт',
}

// Diagram of the sorting rule in the bundled example. It never reads live predictions.
function Routing() {
  const colors=['#fa948e','#7eb9ff','#72d6ad','#f4c371']
  return <svg className="sort-diagram" viewBox="0 0 310 196" aria-hidden="true">
    <g transform="translate(3 6)">
      {Array.from({length:16},(_,i)=>{
        const y=12 + i*10.5
        const end=25+(i%4)*44
        return <g key={i}>
          <path d={'M12 '+y+' H35 C82 '+y+' 92 '+end+' 156 '+end+' H226'}
            stroke={colors[i%4]} strokeWidth={i%5===0?1.8:1} opacity={i%5===0?1:.42} fill="none"/>
          <circle cx={10} cy={y} r="2.4" fill={colors[i%4]}/>
        </g>
      })}
      {colors.map((color,i)=><g key={color} transform={'translate(225 '+(i*44+7)+')'}>
        <circle cx="0" cy="18" r="3" fill={color}/>
        <path d="M0 18H22" stroke={color} strokeWidth="1.6"/>
        <g fill={color} stroke={color} strokeWidth="1.25" strokeLinejoin="round">
          <path d="M23 10 40 1 57 10 40 19Z" fillOpacity=".52"/>
          <path d="M23 10V27L40 36V19Z" fillOpacity=".23"/>
          <path d="M40 19V36L57 27V10Z" fillOpacity=".09"/>
          <path d="M31 6 48 15V21" fill="none"/>
        </g>
      </g>)}
    </g>
  </svg>
}

export function Intro() {
  const {state,go} = useStudio()
  const {run,busy,error} = useAction()
  const {hardware,settings} = state
  const language = document.documentElement.lang.startsWith('en') ? 'en' : 'ru'
  const demo = useQuery<Demo>('demo_info',{language})
  const presets = useQuery<Dict>('presets',{vocab_size})
  const threads = Math.max(1,Math.min(2,settings.threads || 2, Math.floor((hardware.cpu.cores || 2)/2)))
  const train = {...training,threads}
  const estimate = useQuery<Dict>('estimate',presets.data ? {config:presets.data.tiny,train} : null)
  const plan = estimate.data
  const problem = demo.error || presets.error || estimate.error
  const flags = plan ? cautions(plan,hardware,settings,state.root) : []
  const [previous] = useState(()=>sessionStorage.getItem('starter'))
  const old = useQuery<{items:Pipeline[]}>('pipeline_list',previous?{}:null)
  const existing = old.data?.items.find(item=>item.id===previous && !['stopped','completed'].includes(item.status))
  const start = () => run(async ()=>{
    if (!demo.data || !plan || flags.length || state.queue_paused) return
    const title = demo.data.name
    const number = state.jobs.filter(job=>job.kind==='prepare' && job.name.startsWith(title)).length+1
    const chain = await api<Pipeline>('pipeline_new',{
      paths:[demo.data.path], name:number>1 ? title+' №'+number : title, prep:{val_pct:10,test_pct:10,seed:42},
      report:true, seconds:45, benchmark:false, preset:'tiny', vocab_size, train,
    })
    sessionStorage.setItem('starter',chain.id)
    go('home','demo/'+chain.id)
  })
  return <section className="starter panel">
    <div className="starter-intro">
      <div className="starter-text">
        <div className="starter-label"><Workflow/>Первое обучение</div><strong className="welcome">Добро пожаловать в Forge AI Studio</strong>
        <h2>{demo.data?.name || 'Сортировка посылок'}</h2>
        <p>С нуля обучите небольшую модель выбирать цвет ящика по городу доставки. Студия сама подготовит диалоги, соберёт словарь и покажет результат.</p>
        <div className="row">
          {existing ? <Button data-learn="language-start" variant="primary" onClick={()=>go('home','demo/'+existing.id)}>К эксперименту<ArrowRight/></Button> :
            <Button variant="primary" data-learn="language-start" icon={Play} onClick={start} busy={busy}
              disabled={!plan || !demo.data || old.loading || !!flags.length || state.queue_paused}>Обучить на CPU</Button>}
          <span className="secondary">Без загрузок из сети</span>
        </div>
      </div>
      <div className="hero-visual" aria-hidden="true"/>
    </div>
    {problem && <Notice tone="error">{problem} <Button icon={RotateCw} variant="ghost" onClick={()=>{
      demo.reload(); presets.reload(); estimate.reload()
    }}>Повторить</Button></Notice>}
    {error && <Notice tone="error">{error}</Notice>}
    {flags.map(f=><Notice key={f} tone="warn">{f} <button className="text-link" onClick={()=>go('settings')}>Настройки ограничений</button></Notice>)}
    <dl className="demo-cost">
      <div><dt>Диалоги</dt><dd>{num(demo.data?.count)}</dd></div>
      <div><dt>Шаги обучения</dt><dd>{num(train.steps)}</dd></div>
      <div><dt>Потоки CPU</dt><dd>{threads}</dd></div>
      <div><dt>RAM тензоров</dt><dd>{bytes(plan?.ram_bytes)}</dd></div>
      <div><dt>На диске</dt><dd>{bytes(plan?.disk_bytes)}</dd></div>
    </dl>
    <details className="starter-details" data-learn="language-diagram">
      <summary>Как устроен эксперимент</summary><Routing/>
      <p>По плану 80 % примеров идут на обучение, по 10 % на проверку и тест. Реальные доли зависят от распределения диалогов. Студия обучит токенизатор BPE и небольшой Transformer. Ошибка учитывает только ответы и конец реплики.</p>
      <p>Для тренировки задан предел 45 секунд. Подготовка и запись файлов займут дополнительное время. Оценка RAM относится к вычислениям. Процесс Python и библиотеки потребуют дополнительной памяти. Фактическое потребление смотрите в разделе «Обучение».</p>
    </details>
  </section>
}

export function StarterRun({id}:{id:string}) {
  const {state,go}=useStudio()
  const [finished,setFinished]=useState(false)
  const q=useQuery<{items:Pipeline[]}>('pipeline_list',{},finished ? 0 : 1200)
  const chain=q.data?.items.find(item=>item.id===id)
  useEffect(()=>{ setFinished(chain?.status==='completed' || chain?.status==='stopped') },[chain?.status])
  const train=state.jobs.find(item=>item.id===chain?.steps.find(s=>s.kind==='train')?.id)
  useEffect(()=>{
    if(train)window.dispatchEvent(new CustomEvent('forge-submitted',{detail:train}))
  },[train?.id])
  const history=useHistory(train,300)
  if (!chain) return q.loading ? <Loading text="Готовим эксперимент"/> :
    <Notice tone="warn">{q.error || 'Эксперимент отсутствует в текущей библиотеке.'} <button className="text-link" onClick={()=>go('queue','chains')}>Открыть цепочки</button></Notice>
  const done=chain.status==='completed'
  const model=train?.result?.item_id
  return <div className="overview-grid starter-run">
    <Panel title={train ? undefined : chain.name} className="stack">
      {q.error && <Notice tone="error">{q.error}</Notice>}
      {chain.message && <Notice tone="warn">{chain.message}</Notice>}
      {train ? <><RunSummary run={train}/>{history.data?.metrics.length ? <RunChart run={train} rows={history.data.metrics}/> : null}</> :
        <p>Студия подготовит данные и словарь, затем запустит обучение на процессоре. Здесь появится график ошибки.</p>}
      {done && model && <div className="stack">
        <p>Обучение завершено. Проверьте на новом примере, как модель выбирает ящик. Даже при снижении ошибки она может путать города.</p>
        <div className="row">
          <Button variant="primary" data-learn="language-chat" onClick={()=>go('chat',model+'/last/'+(train?.params.sources?.[0]?.id || ''))}>Проверить в чате<ArrowRight/></Button>
          <Button onClick={()=>go('train',train?.id)}>Показатели обучения</Button>
        </div>
      </div>}
    </Panel>
    <Panel title="Ход эксперимента">
      <ol className="starter-stages">
        {chain.steps.map(step=>{
          const job=state.jobs.find(item=>item.id===step.id)
          const Icon = step.status==='completed'?Check : step.status==='running'?LoaderCircle :
            ['queued','pending'].includes(step.status)?Circle:CircleAlert
          const label = step.status==='completed'?'Готово':step.status==='running'?'В работе':
            ['queued','pending'].includes(step.status)?'Ожидание':'Проверьте задачу'
          return <li key={step.kind}><Icon className={step.status==='running'?'spin accent':step.status==='completed'?'positive':''}/>
            <div>{stages[step.kind]}<small>{label} {job?.ended && job.started ? duration(job.ended-job.started) : ''}</small></div>
          </li>
        })}
      </ol>
      {done && <small className="starter-queue">Время этапа включает запуск процесса, чтение данных и запись файлов.</small>}
      <div className="row">
        <Button onClick={()=>go('queue','chain/'+chain.id)}>Открыть цепочку</Button>
        {chain.report && <Reveal path={chain.report} label="Показать отчёт"/>}
      </div>
      {!done && <small className="starter-queue">Можно перейти в другой раздел. Управление доступно в очереди задач.</small>}
    </Panel>
  </div>
}
