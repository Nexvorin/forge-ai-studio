import { useState, type ReactNode } from 'react'
import { Activity, ArrowRight, ChartLine, Download, Lightbulb, LockKeyhole, Pause, Play, RotateCw, Save, Square } from 'lucide-react'
import { active, api, bytes, duration, num, statusText, units, useAction, useQuery, useStudio, type Dict, type History, type Job } from '../studio'
import { Button, Meter, Modal, Notice, Readings, Reveal } from '../ui'
import Chart from '../Chart'
import './training.css'

type Props = { job: Job, preview: ReactNode, onTest: () => void, lesson?: number, metric?: string, children?: ReactNode }
const percentage = new Set(['accuracy', 'precision', 'recall', 'f1', 'iou', 'miou', 'map', 'map50', 'dice'])
const utilization = new Set(['cpu_util','gpu_util'])
const memory = new Set(['ram_used','process_ram','vram_used','peak_vram_bytes'])
const cardOnly = new Set(['vram_used','peak_vram_bytes','gpu_util','temperature'])
const rateNames: Record<string,string> = {
  backbone:'LR · генератор', text:'LR · текстовый энкодер', bridge:'LR · механизм связи',
  vae:'LR · VAE', adapter:'LR · адаптер',
}
const reading = (row:Dict, key:string) => key.startsWith('lr_') ? row.rates?.[key.slice(3)] : row[key]
const terminations:Record<string,string> = {
  steps:'Выполнены все шаги',epochs:'Выполнены все эпохи',tokens:'Достигнут лимит токенов',
  time:'Завершено по времени',target_loss:'Достигнута целевая ошибка',early_stopping:'Ошибка на проверке перестала снижаться',
}
const labels: Record<string, string> = {
  loss: 'Ошибка обучения', accuracy: 'Точность на проверке', val_loss: 'Ошибка на проверке',
  iou: 'Пересечение масок · IoU', miou: 'Среднее IoU', map: 'mAP', map50:'mAP@0.5',
  f1: 'F1', precision: 'Precision', recall: 'Recall', lr: 'Темп обучения', dice: 'Dice',
  ...Object.fromEntries(Object.entries(rateNames).map(([k,label])=>['lr_'+k,label])),
  cpu_util:'Загрузка CPU', gpu_util:'Загрузка GPU', ram_used:'Оперативная память системы',
  process_ram:'RAM процесса', vram_used:'Видеопамять', peak_vram_bytes:'Пик VRAM процесса',
  temperature:'Температура GPU',
}

export function TrainingMonitor({ job, preview, onTest, metric = 'loss', lesson, children }: Props) {
  const { state, refresh, go } = useStudio()
  const { busy, run, error } = useAction()
  const [detail, show] = useState<'stop'|'chart'|'help'|null>(null)
  const [series, select] = useState(metric)
  const { data: history, error: loadError } = useQuery<History>('history',
    { id:job.id, limit:600, status:job.status }, active(job) ? 1100 : 0)
  const hardware = state.hardware
  const cuda = /^cuda(?::[0-9]+)?$/.test(job.device)
  const gpu = cuda ? hardware.gpus.find(g => g.index === Number(job.device.split(':')[1] || 0)) : undefined
  const { status, command } = job
  const metrics = history?.metrics || []
  const measured = metrics.at(-1)
  const latest: Dict = measured && !(job.latest?.step > measured.step && job.latest?.steps)
    ? measured : job.latest || {}
  // The job summary and history have independent refresh intervals. A preceding
  // data-preparation progress event can also have its own, unrelated total.
  const progress = status==='completed' ? 1 :
    Number.isFinite(latest.step) && latest.steps>0 ? Math.min(1,latest.step/latest.steps) : job.progress
  const choices = [...new Set([metric, ...Object.keys(labels)])].filter(k =>
    k === metric || (cuda || !cardOnly.has(k)) && metrics.some(m => Number.isFinite(reading(m,k))))
  const chosen = choices.includes(series) ? series : metric
  const percent = percentage.has(chosen.toLowerCase())
  const util = utilization.has(chosen)
  const ram = memory.has(chosen)
  const unit = percent||util ? '%' : ram ? 'ГиБ' : chosen==='temperature' ? '°C' : ''
  const digits = percent||util||chosen==='temperature' ? 1 : ram ? 3 : chosen.startsWith('lr') ? 8 : 5
  const rows = metrics.filter(m => Number.isFinite(reading(m,chosen))).map(m => ({
    ...m, value:reading(m,chosen) * (percent ? 100 : ram ? 1/(2**30) : 1),
  }))
  const value = rows.at(-1)?.value
  const title = labels[chosen] || chosen
  const running = status === 'running'
  const done = status === 'completed'
  const waiting = running && command !== 'run'
  const inference = job.kind === 'vision_train'
  const language = job.kind === 'train'
  const points = [...new Map((history?.checkpoints || []).map(p=>[p.path,p])).values()].sort((a,b)=>a.step-b.step)
  const first = metrics[0]
  const speed = first && latest.time > first.time && latest.step > first.step ?
    (latest.step - first.step)/(latest.time - first.time) : null
  const elapsed = latest.elapsed ?? job.result.elapsed ?? (job.started ? Math.max(0,(job.ended || state.hardware.time) - job.started) : null)
  const eta = done ? 0 : latest.eta ?? (speed && latest.steps ? Math.max(0,latest.steps - latest.step)/speed : null)
  function control(action: string) {
    run(async () => { await api('control', { id:job.id, action }); show(null); await refresh() })
  }
  const graph = (full=false) => rows.length ? <Chart title={title} data={rows} digits={digits}
    unit={unit} fixed={util ? [0,100] : percent ? [Math.max(0, Math.min(90, Math.floor(Math.min(...rows.map(p=>p.value))/10)*10-10)), 100] : undefined}
    series={[{ key:'value', name:title, color:'var(--curve)' }]} controls={full} large={full}/> :
    <div className="waiting-graph"><ChartLine/><span>{done ? 'Для этой метрики нет измерений' : 'Здесь появится первое измерение'}</span></div>
  return <section className="study-monitor" aria-label="Ход обучения">
    <div className="study-cards">
      <section className="panel study-main">
        <div className="split">
          <h2>{running ? 'Идёт обучение' : done ? 'Обучение завершено' : statusText[status]}</h2>
          {waiting ? <Button busy>{command === 'pause' ? 'Ставим на паузу' : command === 'save' ? 'Сохраняем' : 'Останавливаем'}</Button> :
           active(job) ? <Button variant="default" icon={Pause} busy={busy} onClick={()=>control('pause')}>Пауза</Button> :
           !done && <Button variant="primary" icon={status==='failed' ? RotateCw : Play} busy={busy}
             onClick={()=>control(status === 'failed' ? 'retry' : 'resume')}>{status==='failed' ? 'Повторить' : 'Продолжить'}</Button>}
        </div>
        <div className="study-percent">
          <b>{progress == null ? '—' : num(progress*100, progress>0 && progress<.01 ? 1 : 0)+'%'}</b>
          <span>{latest.epoch != null ? <>Эпоха {num(latest.epoch)}{latest.epochs ? ' из '+num(latest.epochs) : ''}</> : job.stage}</span>
        </div>
        <Meter value={progress} label="Прогресс обучения"/>
        <div className="study-graph-head">
          {choices.length > 1 ?
            <select aria-label="Показатель графика" value={chosen} onChange={e=>select(e.target.value)}>
              {choices.map(k=><option key={k} value={k}>{labels[k] || k}</option>)}
            </select> : <h3>{title}</h3>}
          <strong>{value == null ? '—' : num(value,digits)+(unit && unit!=='%' ? ' ' : '')+unit}</strong>
        </div>
        <div className="study-graph" data-learn="chart">{graph()}</div>
      </section>
      <section className="panel study-preview">
        <h2>{language ? 'Ход эксперимента' : inference ? 'Пример из проверки' : 'Промежуточный результат'}</h2>
        {preview || <div className="waiting-graph"><Activity/>{'Ждём результата модели'}</div>}
      </section>
    </div>
    {(job.error || error || loadError) && <Notice tone="error">{job.error || error || loadError}</Notice>}
    {job.result.reason && !['pause','stop','steps','epochs'].includes(job.result.reason) &&
      <Notice tone={done?'info':'warn'}>{Object.hasOwn(terminations,job.result.reason)?terminations[job.result.reason]:job.result.reason}</Notice>}
    {status==='queued' && state.queue_paused && <Notice tone="warn">Очередь на паузе. <button className="text-link" onClick={()=>go('queue',job.id)}>Перейти в очередь</button></Notice>}
    <aside className="study-explain">
      <Lightbulb/>
      <div>
        <h3>{lesson ? 'Что происходит?' : 'Как понять результат'}</h3>
        <p>{language ? 'Модель учится предсказывать следующий токен. Сравните ошибку на обучении и на отложенных текстах.' :
          inference ? 'Модель учится на одних фото, а мы проверяем её на других.' :
          'Модель учится убирать шум. Сравните промежуточные изображения при одинаковом начальном числе.'}</p>
        <button className="text-link" data-learn="chart-help" onClick={()=>show('help')}>Как читать график</button>
      </div>
      <Button icon={done ? ArrowRight : LockKeyhole} variant="primary" data-learn={language?'guide-test':inference?'vision-test':'imaging-test'}
        disabled={!done} onClick={onTest}>{language?'Проверить модель':inference?'Проверить своё фото':'Создать изображение'}</Button>
    </aside>
    <div className="panel stack study-telemetry">
      <div className="split">
        <h3>Детали запуска</h3>
        <div className="row">
          <Button icon={ChartLine} onClick={()=>show('chart')} disabled={!metrics.length} data-learn="chart-open">Открыть график</Button>
          {running && <Button icon={Save} disabled={waiting || busy} onClick={()=>control('save')}>Сохранить точку</Button>}
          {['running','paused','queued','interrupted'].includes(status) &&
            <Button icon={Square} variant="danger" disabled={waiting || busy} onClick={()=>show('stop')}>Остановить</Button>}
          <Button onClick={()=>go('queue',job.id)}>В очередь</Button>
        </div>
      </div>
      <div className="grid2">
        <Readings rows={[
          ['Шаг', latest.step == null ? '—' : num(latest.step) + (latest.steps ? ' / '+num(latest.steps) : '')],
          ['Прошло',duration(elapsed)], ['Осталось',done ? duration(0) : running ? duration(eta) : '—'],
          ['Устройство',job.device.toUpperCase()],
          ['Темп обучения',latest.lr != null ? num(latest.lr,8) : '—'],
          ['Скорость',units(latest.steps_per_second ?? speed,'шаг/с',2)],
        ]}/>
        <Readings rows={[
          ['Загрузка CPU',units(running ? hardware.cpu.util : latest.cpu_util,'%',1)],
          ['Оперативная память системы',bytes(running ? hardware.ram.used : latest.ram_used)],
          ['RAM процесса',bytes(latest.process_ram)],
          ['Загрузка GPU',cuda ? units(running ? gpu?.util : latest.gpu_util,'%',1) : 'Не используется'],
          ...(cuda ? [
            ['Видеопамять',bytes(running ? gpu?.used : latest.vram_used)],
            ['Пик VRAM процесса',bytes(latest.peak_vram_bytes)],
            ['Температура GPU',units(running ? gpu?.temp : latest.temperature,'°C')],
          ] as [string,string][] : []),
        ]}/>
      </div>
      <small>{cuda ? 'Загрузка CPU и GPU, память системы и видеокарты учитывают все приложения. Пик VRAM относится к тензорам процесса обучения.' :
        'Загрузка CPU и память системы учитывают все приложения. RAM процесса показывает память обучения вместе с его дочерними процессами.'}</small>
      {latest.rates && <Readings className="study-rates" rows={Object.entries(rateNames)
        .filter(([name])=>Number.isFinite(latest.rates[name]))
        .map(([name,label])=>[label,num(latest.rates[name],8)])}/>}
      {points.length>0 && <details className="fold"><summary>Контрольные точки · {points.length}</summary>
        {points.slice().reverse().map((p,i)=><div className="split" key={i}>
          <span>Шаг {num(p.step)}</span>{p.path && <Reveal path={p.path}/>}
        </div>)}
      </details>}
      {history?.warnings.slice(-3).map((w,i)=><Notice tone="warn" key={i}>{w}</Notice>)}
    </div>
    {children}
    {detail === 'help' && <Modal title="Как читать график" onClose={()=>show(null)}>
      <p>Проведите курсором по линии или выберите точку стрелками. По горизонтали показаны шаги, по вертикали — выбранная метрика.</p>
      <p>Точность и IoU обычно растут, а ошибка снижается. Если ошибка на обучении падает, а на проверке несколько раз подряд растёт, модель может запоминать примеры.</p>
      <p>Сравните разные контрольные точки на новых данных. У генератора дополнительно оцените картинки. Одна цифра не показывает качество изображения.</p>
      <Button icon={ChartLine} onClick={()=>show('chart')} disabled={!metrics.length}>Открыть график</Button>
    </Modal>}
    {detail === 'chart' && <Modal title={title} className="run-detail" onClose={()=>show(null)}>
      {graph(true)}
      <Button icon={Download} busy={busy} onClick={()=>run(async()=>{
        const result = await api('report',{id:job.id, format:'html', lang:document.documentElement.lang})
        if (result.path && window.forge) await window.forge.reveal(result.path)
        await refresh()
      })}>Сохранить отчёт</Button>
    </Modal>}
    {detail === 'stop' && <Modal title="Остановить задачу?" onClose={()=>show(null)} actions={<>
      <Button onClick={()=>show(null)}>Отмена</Button>
      <Button variant="danger" busy={busy} onClick={()=>control('stop')}>Остановить</Button>
    </>}><p>Остановка выполняется на границе шага. Дождитесь записи контрольной точки.</p></Modal>}
  </section>
}
