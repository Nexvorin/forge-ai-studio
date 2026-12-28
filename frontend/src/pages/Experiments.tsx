import { useState } from 'react'
import { ArrowRight, Copy, FlaskConical, GitBranch, SlidersHorizontal } from 'lucide-react'
import { dateTime, deviceName, duration, num, setupTarget, shortNum, units, useStudio, type Dict, type History, type Item, type Job } from '../studio'
import { Button, Empty, Loading, Notice, Page, Panel, Readings, Status, TabBar, Toggle } from '../ui'
import Chart from '../Chart'
import RecordList from '../RecordList'
import { RecordActions } from '../modelTools'
import { metrics, metricScale, Report, TransferReadings, useHistory } from '../runs'
import { Sweep, SweepSummary } from '../Sweep'
import '../experiments.css'

const labels:Record<string,string> = {
  layers:'Блоки',width:'Ширина',ffn:'FFN',context:'Контекст',heads:'Головы',kv_heads:'Головы KV',vocab_size:'Словарь',
  activation:'Активация',position:'Позиции',norm:'Норма',family:'Семейство',bias:'Смещения',dropout:'Доля отключений',
  tie_weights:'Общие веса',window:'Окно внимания',rope_theta:'Основание RoPE',init_std:'Разброс весов',norm_eps:'Эпсилон',
  head_dim:'Размерность головы',vocab_padding:'Дополнение словаря',lr:'Темп обучения',batch_size:'Микропакет',
  accumulation:'Накопление',threads:'Потоки',device:'Устройство',seed:'Начальное число',steps:'Шаги',precision:'Точность',
  mode:'Режим',optimizer:'Оптимизатор',schedule:'Расписание',train_layers:'Обучаемые блоки',targets:'Целевые проекции',
  max_seconds:'Лимит времени, с',max_tokens:'Лимит токенов',max_epochs:'Лимит эпох',prompts:'Контрольные запросы',
  rank:'Ранг',alpha:'Альфа',weight_decay:'Регуляризация весов',clip:'Ограничение градиента',warmup_steps:'Разогрев',
  eval_interval:'Интервал проверки',save_interval:'Интервал записи',save_seconds:'Таймер записи',keep:'Хранить точек',
  gradient_checkpointing:'Пересчёт активаций',sample_interval:'Интервал генерации',sample_tokens:'Длина ответа',
  target_loss:'Целевая ошибка',patience:'Проверок без улучшения',log_interval:'Запись в журнал',sequence_length:'Длина окна',
  prefetch:'Предзагрузка',auto_batch:'Подбор микропакета',eval_batches:'Пакетов проверки',whole_examples:'Целые диалоги',
  lora_dropout:'Регуляризация LoRA',disk_gb:'Резерв диска, ГиБ',gpu_temp:'Температура GPU',vram_gb:'Лимит VRAM, ГиБ',
  ram_gb:'Лимит RAM, ГиБ',hysteresis:'Гистерезис',energy_kwh:'Лимит энергии GPU',
  objective:'Целевая функция',ce_weight:'Вес CE',dpo_beta:'Коэффициент DPO',qlora:'Основа NF4',
}
const chartMetrics:typeof metrics = {loss:metrics.loss,val_loss:['Проверка',4,''],...Object.fromEntries(Object.entries(metrics).filter(([key]) => key !== 'loss'))}

function readable(value:unknown): string {
  if (typeof value === 'number') return num(value,12)
  if (typeof value === 'boolean') return value ? 'Да' : 'Нет'
  if (Array.isArray(value)) return value.length ? value.map(readable).join(' · ') : 'Нет'
  if (value && typeof value === 'object') return JSON.stringify(value)
  return String(value ?? 'Не задано')
}

function references(job:Job,items:Item[]) {
  const ref = (id:string) => {
    const item = items.find(i => i.id === id)
    return id ? (item ? item.name + ' · ' + id.slice(0,8) : 'Недоступно · ' + id.slice(0,8)) : 'С нуля'
  }
  const sources = job.params.sources.map((s:Dict) => ref(s.id) + ' × ' + num(s.weight,4))
  return {
    'Базовая модель':ref(job.params.base),'Контрольная точка':job.params.checkpoint,
    'Токенизатор':ref(job.params.tokenizer),'Корпус':sources,
  }
}

function Parameters({job,other}:{job:Job,other?:Job}) {
  const {state} = useStudio()
  const [changesOnly,setChangesOnly] = useState(false)
  const groups: [string,Dict,Dict][] = [
    ['Источники',references(job,state.items),other ? references(other,state.items) : {}],
    ['Архитектура',job.params.config,other?.params.config || {}],['Обучение',job.params.train,other?.params.train || {}],
    ['Пределы',job.params.limits || {},other?.params.limits || {}],
  ]
  const rows = groups.flatMap(([title,a,b]) => [...new Set([...Object.keys(a),...Object.keys(b)])].map(key => ({
    title,key,a:a[key],b:b[key],changed:!!other && JSON.stringify(a[key]) !== JSON.stringify(b[key]),
  })))
  return <div className="stack">
    {other && <div className="split"><Toggle checked={changesOnly} onChange={setChangesOnly}>Только отличия</Toggle>
      <small>Отличий · {rows.filter(row => row.changed).length}</small></div>}
    <div className="table-wrap"><table className="parameter-table">
      <thead><tr><th>Раздел</th><th>Параметр</th><th>{job.name}</th>{other && <th>{other.name}</th>}</tr></thead>
      <tbody>{rows.filter(row => !other || !changesOnly || row.changed).map(row => <tr key={row.title+row.key} className={row.changed ? 'changed':''}>
        <td>{row.title}</td><td title={row.key}>{labels[row.key] || row.key}</td>
        <td>{readable(row.a)}</td>{other && <td>{readable(row.b)}</td>}
      </tr>)}</tbody>
    </table></div>
  </div>
}

function Curves({ job,a,other,b }: {job:Job,a:History,other?:Job,b?:History}) {
  const [metric,setMetric] = useState('loss')
  const [title,digits,unit] = chartMetrics[metric]
  const values = new Map<number,Dict>()
  function append(rows:Dict[],field:string) {
    for (const row of rows) if (Number.isFinite(row[metric])) {
      const point = values.get(row.step) || {step:row.step}
      point[field] = metricScale(metric,row[metric])
      values.set(row.step,point)
    }
  }
  append(a.metrics,'left')
  if (b && other) append(b.metrics,'right')
  const data = [...values.values()].sort((left,right) => left.step-right.step)
  return <div className="stack">
    <div className="row"><select aria-label="Метрика графика" className="metric-select" value={metric} onChange={e => setMetric(e.target.value)}>
      {Object.entries(chartMetrics).filter(([key]) => key === metric || a.metrics.some(row => row[key] != null) || b?.metrics.some(row => row[key] != null))
        .map(([key,[label]]) => <option key={key} value={key}>{label}</option>)}
    </select></div>
    <Chart key={metric + other?.id} title={title} data={data} digits={digits} unit={unit} controls large
      series={[{key:'left',name:job.name,sparse:!!other || metric === 'val_loss'},...(other ? [{key:'right',name:other.name,sparse:true}] : [])]}/>
    <small>Точки совмещены по номеру шага. На длинных запусках видна выборка журнала. Шаги с разным размером пакета могут соответствовать разному числу токенов.</small>
  </div>
}

function Result({ job,history }: {job:Job,history?:History}) {
  const {state,go} = useStudio()
  const item = state.items.find(row => row.meta.job_id === job.id && row.kind === 'model')
  const latest = job.latest
  const val = history?.metrics.findLast(row => row.val_loss != null)
  const hw = history?.environment?.hardware
  const parameters = item?.meta.parameters ?? history?.environment?.estimate?.parameters
  const versions = history?.environment?.versions
  return <div className="stack">
    <div className="split"><strong>{job.name}</strong><Status value={job.status}/></div>
    <Readings className="ruled" rows={[
      ['Создан', dateTime(job.created)],['Параметры',num(parameters)],['Устройство',deviceName(job.device)],
      ['Время обучения',duration(latest.elapsed)],['Шаги',num(latest.step)],['Токены',shortNum(latest.tokens)],
      ['Ошибка обучения',num(latest.loss,5)],['Последняя проверка', num(val?.val_loss,5)],['Скорость', units(latest.tps,'ток/с',2)],
      ...(job.device === 'cpu' ? [] : [['Энергия GPU',units(latest.energy_kwh,'кВт·ч',6)],['Расходы на GPU',units(latest.cost,'₽',3)]] as [string,string][]),
    ]}/>
    <TransferReadings job={job}/>
    {hw && <small>{[hw.cpu?.name, ...((hw.gpus || []).map((gpu:Dict) => gpu.name))].filter(Boolean).join(' · ')}</small>}
    {versions && <small>{Object.entries(versions).map(([k,v]) => k + ' ' + String(v)).join(' · ')}</small>}
    {job.notes && <p className="secondary" style={{whiteSpace:'pre-wrap'}}>{job.notes}</p>}
    {job.error && <Notice tone="error">{job.error}</Notice>}
    {job.result.reason && <small>{job.result.reason}</small>}
    <div className="row">
      <Button onClick={() => go('train',job.id)}>Обучение и точки<ArrowRight/></Button>
      {item && <Button icon={GitBranch} onClick={() => go('tune',item.id)}>Новая ветка</Button>}
      {item && <Button variant="ghost" onClick={() => go('models',item.id)}>Модель</Button>}
    </div>
  </div>
}

function Details({ job,jobs }: {job:Job,jobs:Job[]}) {
  const {go} = useStudio()
  const [tab,setTab] = useState('results')
  const [compare,setCompare] = useState('')
  const [sweep,setSweep] = useState(false)
  const other = jobs.find(row => row.id === compare)
  const a = useHistory(job,3000)
  const b = useHistory(other,3000)
  return <div className="stack">
    <Panel title={job.name} actions={<RecordActions record={job}/>}>
      <div className="stack">
        <div className="row">
          <Button icon={Copy} onClick={() => go(...setupTarget(job))}>{job.params.distill_id ? 'Настройки дистилляции' : 'Дублировать'}</Button>
          {!job.params.distill_id && <Button icon={SlidersHorizontal} onClick={() => setSweep(true)}>Подбор параметров</Button>}
          <Report id={job.id}/>
        </div>
        <div className="split">
          <TabBar label="Данные эксперимента" value={tab} onChange={setTab} tabs={[['results','Итоги'],['charts','Графики'],['params','Конфигурация']]}/>
          <select className="run-select" aria-label="Сравнить с экспериментом" value={compare} onChange={e => setCompare(e.target.value)}>
            <option value="">Сравнить с…</option>
            {jobs.filter(row => row.id !== job.id).map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
          </select>
        </div>
        {(a.error || b.error) && <Notice tone="error">{a.error || b.error}</Notice>}
        {tab === 'results' && <div className={other ? 'grid2 paired-results' : ''}>
          <Result job={job} history={a.data}/>{other && <Result job={other} history={b.data}/>}
        </div>}
        {tab === 'charts' && (a.data ? <Curves job={job} a={a.data} other={other} b={b.data}/> : a.loading && <Loading/>)}
        {tab === 'params' && <Parameters job={job} other={other}/>}
      </div>
    </Panel>
    {job.params.series?.id && <SweepSummary job={job}/>}
    {sweep && <Sweep job={job} close={() => setSweep(false)}/>}
  </div>
}

export default function Experiments() {
  const { state,target,go } = useStudio()
  const [selected,setSelected] = useState(target)
  const jobs = state.jobs.filter(row => row.kind === 'train')
  const job = jobs.find(row => row.id === selected) || jobs[0]
  return <Page title="Эксперименты" actions={<Button variant="primary" onClick={() => go('create')}>Новый запуск</Button>}>
    {!job ? <Empty icon={FlaskConical} title="В студии ещё не запускали обучение" actions={<Button onClick={() => go('train')}>Открыть мониторинг</Button>}>
      Здесь можно сопоставить графики, отметить удачные эксперименты и повторить запуск с другими настройками.
    </Empty> : <div className="records">
      <RecordList entries={jobs} id={job.id} label="Найти эксперимент" onSelect={item => setSelected(item.id)} details={row =>
        <div className="split"><Status value={row.status}/><small>{dateTime(row.created)}</small></div>}/>
      <Details key={job.id} job={job} jobs={jobs}/>
    </div>}
  </Page>
}
