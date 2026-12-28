import { useEffect, useState } from 'react'
import { ArrowRight, CalendarClock, Download, Pause, Play, RotateCw, Save, Square, TrendingDown, TrendingUp, Minus } from 'lucide-react'
import Chart, { type Series } from './Chart'
import { active, api, bytes, dateTime, deviceName, duration, num, shortNum, units, useAction, useQuery, useStudio,
  type Dict, type External, type History, type Job, type Schedule } from './studio'
import { Button, Empty, Field, Meter, Modal, Notice, NumberField, Readings, Reveal, Status } from './ui'
import './runs.css'

export type Run = Job | External
export const nativeRun = (run: Run): run is Job => 'id' in run
export const runKey = (run: Run) => nativeRun(run) ? run.id : 'myai'
export const runTitle = (run: Run) => nativeRun(run) ? run.name : run.name + ' · внешний процесс'
export const availableRuns = (jobs: Job[], external: External | null) => {
  const runs: Run[] = jobs.filter(job => job.kind === 'train')
  if (external && (external.available || external.history.length)) runs.push(external)
  return runs.sort((a, b) => Number(b.status === 'running') - Number(a.status === 'running') || (b.updated || 0) - (a.updated || 0))
}

const labels: Record<string, string> = {
  base: 'Предобучение', chat: 'Диалоги', pretrain: 'Предобучение', sft: 'Обучение на ответах',
  lora: 'Адаптер LoRA', lora_sft: 'Адаптер LoRA на ответах',
}
const goals: Record<string,string> = {dpo:'Предпочтения · DPO',logits:'Дистилляция · полные логиты',topk:'Дистилляция · Top-K'}
export function runStage(run: Run) {
  if (!nativeRun(run)) return labels[run.latest.stage] || 'Внешний журнал'
  if (goals[run.params.train?.objective]) return goals[run.params.train.objective]
  const mode = labels[run.params.train?.mode] || run.stage
  return run.params.train?.qlora ? mode + ' · NF4' : mode
}

export function JobControls({ job }: { job: Job }) {
  const { refresh, toast } = useStudio()
  const { busy, run } = useAction()
  const [stop, setStop] = useState(false)
  const { id, status, kind, command } = job
  const training = ['train','vision_train','imaging_train'].includes(kind)
  const waiting = command && command !== 'run' && status === 'running'
  function control(action: string) {
    run(async () => {
      const result = await api<Job>('control', { id, action })
      setStop(false)
      await refresh()
      if (result.command === 'save') toast('Запрошено сохранение контрольной точки', 'info')
    })
  }
  if (status === 'completed') return null
  if (waiting) return <Button busy>{command === 'save' ? 'Сохраняем' : command === 'pause' ? 'Ставим на паузу' : 'Останавливаем'}</Button>
  return <div className="row">
    {status === 'running' && training && <Button icon={Save} disabled={busy} onClick={() => control('save')}>Сохранить точку</Button>}
    {(status === 'queued' || (status === 'running' && ['train','vision_train','imaging_train','prepare','revise','train_tokenizer','build_index','download','export_dataset',
      'distill_generate','distill_judge','distill_pack','distill_eval','distill_compare','synthesize'].includes(kind))) &&
      <Button icon={Pause} disabled={busy} onClick={() => control('pause')}>Пауза</Button>}
    {(status === 'paused' || status === 'interrupted' || (status === 'stopped' && training)) &&
      <Button variant="primary" icon={Play} busy={busy} onClick={() => control('resume')}>Продолжить</Button>}
    {status === 'failed' && <Button icon={RotateCw} busy={busy} onClick={() => control('retry')}>Повторить</Button>}
    {['running','paused','interrupted','queued'].includes(status) &&
      <Button variant="danger" icon={Square} disabled={busy} onClick={() => setStop(true)}>Остановить</Button>}
    {stop && <Modal title="Остановить задачу?" onClose={() => setStop(false)} actions={<>
      <Button onClick={() => setStop(false)}>Отмена</Button>
      <Button variant="danger" busy={busy} onClick={() => control('stop')}>Остановить</Button>
    </>}>
      <p>«{job.name}»</p>
      <p className="secondary">{training ? 'Остановка выполняется на границе шага. Дождитесь записи контрольной точки.' : 'Обработка прервётся. Незавершённые результаты могут быть недоступны.'}</p>
    </Modal>}
  </div>
}

export function useHistory(run?: Run, limit = 1200) {
  const key = run ? runKey(run) : ''
  const query = useQuery<History>('history', key ? { id: key, limit } : null, run?.status === 'running' ? 3000 : 0)
  const reload = query.reload
  const status = run?.status
  useEffect(() => { if (status && status !== 'running') reload() }, [status, reload])
  return query
}

export function RunSummary({ run, details = false }: { run: Run, details?: boolean }) {
  const { state,go } = useStudio()
  const ext = !nativeRun(run)
  const live = run.status === 'running'
  const metric = run.latest || {}
  const progress = run.progress
  const name = run.name
  const train = ext ? {} : run.params.train || {}
  const metricRows = [
    ['Ошибка', num(metric.loss, 4), goals[train.objective] ? 'Целевая функция текущего способа обучения.' : 'Средняя ошибка предсказания следующего токена за интервал.'],
    ['Скорость', num(metric.tps), 'Число обработанных токенов в секунду.', 'ток/с'],
    ['Токены', shortNum(metric.tokens), 'Обработанные позиции, включая повторы.'],
    [live ? 'Осталось' : 'Длительность', duration(live ? metric.eta : metric.elapsed), live ? 'Оценка на основе текущей скорости или бюджета.' : 'Время работы обучения.'],
  ]
  const params = ext ? run.parameters : run.params.parameters ?? run.result.parameters ??
    state.items.find(item => item.kind === 'model' && item.meta.job_id === run.id)?.meta.parameters
  return <div className="run-summary">
    <div className="split">
      <div className="run-name"><h2>{name}</h2><Status value={run.status}>{live ? 'Обучается' : undefined}</Status></div>
      {details ? (ext ? <Reveal path={run.log_path} label="Журнал"/> : <JobControls job={run}/>) :
        <Button variant="ghost" className="link" onClick={() => go('train', runKey(run))}>Подробнее<ArrowRight/></Button>}
    </div>
    <div className="row run-caption">
      <span>{runStage(run)}</span>
      {params != null && <span title={num(params)}>Параметры · {shortNum(params)}</span>}
      <span>{ext ? 'Внешний процесс · только чтение' : deviceName(run.device) + (train.precision ? ' · ' + train.precision.toUpperCase() : '')}</span>
    </div>
    <div className="run-progress">
      <div className="split">
        <span>{metric.step == null ? ext ? 'Журнал обучения' : run.stage : 'Шаг ' + num(metric.step) + (metric.steps ? ' из ' + num(metric.steps) : '')}</span>
        {progress != null && <strong>{num(progress * 100, 1)} %</strong>}
      </div>
      <Meter value={progress} label={'Прогресс обучения ' + name}/>
    </div>
    <dl className="run-metrics">
      {metricRows.map(([key, value, hint, unit]) => <div key={key} title={hint}><dt>{key}</dt><dd>{value}{unit && metric.tps != null && <small>{unit}</small>}</dd></div>)}
    </dl>
  </div>
}

export const metrics: Record<string, [string, number, string]> = {
  loss: ['Ошибка', 4, ''], perplexity: ['Перплексия', 3, ''], lr: ['Темп обучения', 8, ''],
  tps: ['Скорость', 1, 'ток/с'], grad_norm: ['Норма градиента', 4, ''], step_ms: ['Время шага', 2, 'мс'],
  cpu_util: ['Загрузка CPU', 1, '%'], gpu_util: ['Загрузка GPU', 1, '%'],
  temperature: ['Температура GPU', 1, '°C'], power: ['Мощность GPU', 1, 'Вт'],
  vram_used: ['Видеопамять', 2, 'ГиБ'], peak_vram_bytes: ['Пик VRAM процесса', 2, 'ГиБ'],
  ram_used: ['Оперативная память системы', 2, 'ГиБ'], energy_kwh: ['Энергия GPU', 5, 'кВт·ч'],
  data_ms: ['Подготовка данных', 3, 'мс'], process_ram: ['RAM процесса', 2, 'ГиБ'], epoch: ['Эпоха', 3, ''],
  supervised_tokens: ['Обучающие токены', 0, ''], padded_tokens: ['Токены заполнения', 0, ''],
  val_loss: ['Проверка', 4, ''], val_perplexity:['Перплексия на проверке',3,''],
  ce_loss: ['Ошибка CE',5,''], kl_loss:['Расхождение KL',5,''], soft_loss:['Ошибка T² × KL',5,''],
  tail_mass:['Масса вне Top-K',5,''], pairs:['Обработанные пары',0,''],
  preference_accuracy:['Доля верных предпочтений',4,''], reward_margin:['Разность наград',5,''],
  chosen_logp:['Логарифм P выбранного',5,''], rejected_logp:['Логарифм P отклонённого',5,''],
}
export function metricScale(key: string, value?: number) {
  return ['vram_used','ram_used','process_ram','peak_vram_bytes'].includes(key) && value != null ? value / 2 ** 30 : value
}

function ValidationSummary({rows}:{rows:Dict[]}) {
  const checks=rows.filter(row=>Number.isFinite(row.val_loss))
  const current=checks.at(-1)
  const previous=checks.at(-2)
  if (!current) return <small>Нет контрольных замеров за этот период. Для проверки нужна отдельная выборка и ненулевой интервал.</small>
  if (!previous) return <small>Первая проверка · шаг {num(current.step)} · ошибка {num(current.val_loss,5)}. Для сравнения нужен ещё один замер.</small>
  const best=checks.reduce((result,row)=>row.val_loss<result.val_loss?row:result)
  const delta=current.val_loss-previous.val_loss
  const Icon=delta<0?TrendingDown:delta>0?TrendingUp:Minus
  const trend=delta<0?'Ошибка проверки снизилась':delta>0?'Ошибка проверки выросла':'Ошибка проверки не изменилась'
  const rising=checks.length>=4 && checks.slice(-3).every((r,i)=>r.val_loss>checks[checks.length-4+i].val_loss)
  return <div className="validation-summary">
    <div className="split">
      <div className="row"><Icon className={delta<0?'positive':delta>0?'warning':'muted'}/><strong>{trend}</strong></div>
      <span>{num(previous.val_loss,5)} → {num(current.val_loss,5)}</span>
    </div>
    <div className="split"><small>Шаги {num(previous.step)} и {num(current.step)}</small>
      <small>Минимум на графике · {num(best.val_loss,5)} · шаг {num(best.step)}</small></div>
    {rising && <p className="warning">Три роста подряд. Если ошибка обучения при этом падает, проверьте раннюю точку на тех же вопросах.</p>}
    <details><summary>Как понимать проверку</summary>
      <p>Меньшая ошибка означает более точное предсказание токенов на отложенных примерах. Сравните ответы на своих вопросах, чтобы проверить факты и стиль. Минимум рассчитан по видимым замерам за выбранный период.</p>
    </details>
  </div>
}

export function RunChart({ run, rows, detailed }: { run: Run, rows: Dict[], detailed?: boolean }) {
  const [key, setKey] = useState('loss')
  const [range, setRange] = useState(0)
  const ext = !nativeRun(run)
  const transfer = !ext && goals[run.params.train?.objective]
  const [label, digits, unit] = metrics[key]
  const series: Series[] = key === 'loss' && !transfer
    ? [{ key, name: 'Обучение' }, ...(ext ? [{ key: 'wiki', name: 'Статьи', sparse: true }, { key: 'chat', name: 'Диалоги', sparse: true }] :
       [{ key: 'val_loss', name: 'Проверка', sparse: true }])]
    : [{ key, name: label, sparse:key === 'val_loss' || key === 'val_perplexity' }]
  const end = rows.at(-1)?.elapsed
  const points = range && end != null ? rows.filter(row => row.elapsed >= end - range) : rows
  const data = unit === 'ГиБ' ? points.map(row => ({ ...row, [key]: metricScale(key, row[key]) })) : points
  const hasHistory = rows.length > 0
  return <div className="run-chart">
    <div className="split">
      <div className="row">
        <select className="metric-select" aria-label="Метрика графика" value={key} onChange={e => setKey(e.target.value)}>
          {Object.entries(metrics).filter(([k]) => ['loss','lr','tps','grad_norm','step_ms'].includes(k) ||
            k === key || rows.some(row => row[k] != null))
            .map(([k, [name]]) => <option key={k} value={k}>{name}</option>)}
        </select>
      </div>
      {hasHistory && end != null && <div className="time-filter" role="group" aria-label="Интервал графика">
        {[[300, '5 мин'], [900, '15 мин'], [3600, '1 ч'], [0, 'Всё']].map(([value, name]) =>
          <button key={value} type="button" aria-pressed={range === value} onClick={() => setRange(Number(value))}>{name}</button>)}
      </div>}
    </div>
    <Chart key={key} title={label} data={data} series={series} digits={digits} unit={unit} large={detailed} controls={detailed}
      fixed={key === 'cpu_util' || key === 'gpu_util' ? [0, 100] : undefined}/>
    {!ext && hasHistory && (key==='val_loss' || (key==='loss' && !transfer)) && <ValidationSummary rows={points}/>}
  </div>
}

export function TransferReadings({job}:{job:Job}) {
  const {go} = useStudio()
  const objective = job.params.train?.objective
  const latest = job.latest
  if (!goals[objective]) return null
  const dpo = objective === 'dpo'
  return <div className="stack tight">
    <h3>{goals[objective]}</h3>
    {dpo ? <Readings rows={[
      ['Пары',num(latest.pairs)],['Коэффициент β',num(latest.dpo_beta,5)],
      ['Верный выбор',units(latest.preference_accuracy == null ? null : latest.preference_accuracy * 100,'%',2)],
      ['Разность наград',num(latest.reward_margin,5)],
      ['Логарифм P выбранного',num(latest.chosen_logp,4)],['Логарифм P отклонённого',num(latest.rejected_logp,4)],
    ]}/> : <Readings rows={[
      ['Ошибка CE',num(latest.ce_loss,5)],['KL',num(latest.kl_loss,5)],['T² × KL',num(latest.soft_loss,5)],
      ['Температура',num(latest.distill_temperature,3)],['Вес CE',num(latest.ce_weight,4)],
      ...(objective === 'topk' ? [['Размер Top-K',num(latest.k)],['Масса вне Top-K',num(latest.tail_mass,5)]] as [string,string][] : []),
    ]}/>}
    <small>Проверка использует перекрёстную энтропию. Сравнивайте с обучением только при одинаковой целевой функции.
      {objective === 'topk' && ' В KL для Top-K редкие варианты объединены в одну категорию.'}</small>
    {job.params.distill_id && <Button className="link" variant="ghost" onClick={() => go('distill',job.params.distill_id)}>К дистилляции<ArrowRight/></Button>}
  </div>
}

export function TrainingDetails({ run, rows }: { run: Run, rows: Dict[] }) {
  const { state } = useStudio()
  const current = run.latest || {}
  const val = rows.findLast(row => row.val_loss != null)
  const native = nativeRun(run)
  // The worker samples the machine once more after saving the model. Compare
  // point-in-time readings at the plotted step, keeping final cumulative energy.
  const measured=rows.at(-1)
  const sensors=native && measured && measured.step===current.step ? measured : current
  const batch = native ? run.params.train?.batch_size : current.batch_size
  const annotation = val ? ' · шаг ' + num(val.step) : ''
  const cost = current.cost ?? (state.settings.tariff != null && current.energy_kwh != null ? state.settings.tariff * current.energy_kwh : null)
  return <div className="stack">
    <Readings rows={[
      ['Время работы', duration(current.elapsed)],
      ['Эпоха', num(current.epoch, 3)],
      ['Размер пакета', num(batch)],
      ['Время шага', units(current.step_ms, 'мс', 2)],
    ]}/>
    <div className="stack tight">
    <h3>Качество и оптимизация</h3>
    <Readings rows={[
      ...((native && run.params.train?.objective === 'dpo') ? [['Перплексия проверки', num(val?.val_perplexity,2)] as [string,string]] :
        [['Перплексия', num(current.perplexity, 2)] as [string,string]]),
      ['Темп обучения', num(current.lr, 8)],
      ['Норма градиента', num(current.grad_norm, 4)],
      [native ? 'Проверка' + annotation : 'Диалоги' + annotation, num(val?.val_loss, 4)],
      ...(!native ? [['Статьи' + annotation, num(val?.wiki, 4)] as [string,string]] : []),
    ]}/></div>
    {!native && <><hr/><h3>Параметры модели</h3><Readings rows={[
      ['Параметры', num(run.parameters)], ['Словарь', num(run.vocab_size)], ['Контекст', num(run.context)],
    ]}/><small>Ошибка на статьях и диалогах измеряется на фиксированных проверочных примерах MyAI.</small></>}
    {native && <>
      <TransferReadings job={run}/>
      <h3>Память и данные</h3>
      <Readings rows={[
        ['Подготовка данных', units(current.data_ms, 'мс', 3)],
        ['Загрузка CPU', units(sensors.cpu_util, '%', 1)],
        ['Оперативная память системы', bytes(sensors.ram_used)], ['RAM процесса', bytes(sensors.process_ram)],
        ...(run.device === 'cpu' ? [['Загрузка GPU', 'Не используется'] as [string,string]] : []),
        ['Обучающие токены', num(current.supervised_tokens)],
        ...(run.result?.nf4_weights_bytes ? [['Веса в памяти',bytes(run.result.resident_weights_bytes)], ['Из них NF4',bytes(run.result.nf4_weights_bytes)]] as [string,string][] : []),
        ...(current.padded_tokens ? [['Токены заполнения', num(current.padded_tokens)] as [string,string]] : []),
      ]}/>
      <small>{run.device==='cpu' ? 'Загрузка CPU и память системы учитывают все приложения. RAM процесса показывает память обучения вместе с его дочерними процессами.' :
        'Загрузка CPU и GPU, память системы и видеокарты учитывают все приложения. Пик VRAM относится к тензорам процесса обучения.'}</small>
      {run.device !== 'cpu' && <>
      <h3>Видеокарта и энергия{' · '}{deviceName(run.device)}</h3>
      <Readings rows={[
        ['Загрузка GPU', units(sensors.gpu_util, '%')], ['Температура GPU', units(sensors.temperature, '°C')],
        ['Видеопамять', bytes(sensors.vram_used)], ['Пик VRAM процесса', bytes(sensors.peak_vram_bytes)],
        ['Мощность GPU', units(sensors.power, 'Вт', 1)],
        ['Энергия GPU', units(current.energy_kwh, 'кВт·ч', 5)], ['Расходы на GPU', units(cost, '₽', 3)],
      ]}/>
      {current.energy_kwh != null && current.elapsed > 0 && current.eta > 0 && !current.energy_incomplete &&
        <small>До конца ещё около {units(current.energy_kwh * current.eta / current.elapsed, 'кВт·ч', 5)}
          {cost != null && ' · ' + units(cost * current.eta / current.elapsed, '₽', 3)} по средней мощности видеокарты за запуск.</small>}
      {current.energy_incomplete && <small className="warning">Часть показаний мощности пропущена. Затраты учтены не полностью.</small>}
      </>}
    </>}
    <small>Последнее измерение · {dateTime(current.time || run.updated)}</small>
  </div>
}

export function Report({ id }: { id: string }) {
  const [format, setFormat] = useState('html')
  const [path, setPath] = useState('')
  const { busy, run } = useAction()
  return <div className="row report">
    <select aria-label="Формат отчёта" value={format} onChange={e => { setFormat(e.target.value); setPath('') }}>
      <option value="html">HTML</option><option value="json">JSON</option><option value="csv">CSV</option>
    </select>
    <Button icon={Download} busy={busy} onClick={() => run(async () => setPath((await api('report', { id, format })).path))}>Выгрузить отчёт</Button>
    {path && <Reveal path={path} label="Показать отчёт"/>}
  </div>
}

export function ScheduleFields({ value, set, current }: { value: Schedule, set: (value: Schedule) => void, current?: string }) {
  const { state } = useStudio()
  const when = value.run_at ? new Date(value.run_at * 1000) : null
  const local = when ? new Date(when.getTime() - when.getTimezoneOffset() * 60000).toISOString().slice(0, 16) : ''
  const pending = state.jobs.filter(j => (active(j) || j.status === 'paused' || value.after?.includes(j.id)) && j.id !== current)
  return <div className="stack">
    <div className="grid2">
      <Field label="Запуск по местному времени" hint="Оставьте пустым для ближайшего свободного места.">
        <input type="datetime-local" value={local} onChange={e => set({ ...value, run_at: e.target.value ? new Date(e.target.value).getTime() / 1000 : null })}/>
      </Field>
      <NumberField label="Приоритет" min={-10} max={10} hint="Выше число — раньше старт, от −10 до 10." value={value.priority ?? 0} onChange={priority => set({ ...value, priority })}/>
    </div>
    {pending.length > 0 && <Field label="Дождаться завершения задач" hint="Для выбора нескольких удерживайте Ctrl.">
      <select multiple value={value.after || []} onChange={e => set({ ...value, after: Array.from(e.target.selectedOptions, option => option.value) })}>
        {pending.map(job => <option key={job.id} value={job.id}>{job.name} · {job.stage}</option>)}
      </select>
    </Field>}
    {state.queue_paused && <Notice tone="warn">Запуск новых задач приостановлен в очереди.</Notice>}
  </div>
}

export function ScheduleButton({ job }: { job: Job }) {
  const { refresh } = useStudio()
  const [options, setOptions] = useState<Schedule>()
  const { run, busy, error } = useAction()
  return <>
    <Button icon={CalendarClock} onClick={() => setOptions({ priority: job.priority, after: job.after, run_at: job.run_at })}>Расписание</Button>
    {options && <Modal title="Условия запуска" onClose={() => setOptions(undefined)} actions={<Button variant="primary" busy={busy} onClick={() => run(async () => {
      await api('schedule', { id: job.id, ...options })
      await refresh()
      setOptions(undefined)
    })}>Сохранить</Button>}>
      <ScheduleFields value={options} set={setOptions} current={job.id}/>
      {error && <Notice tone="error">{error}</Notice>}
    </Modal>}
  </>
}

export function NoTraining() {
  const { go } = useStudio()
  return <Empty title="Здесь будут показатели обучения" actions={<Button variant="primary" onClick={() => go('create')}>Создать модель</Button>}>
    Подключите обучающие материалы и токенизатор, затем настройте первый запуск.
  </Empty>
}
