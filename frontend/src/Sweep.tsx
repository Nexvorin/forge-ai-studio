import { useState } from 'react'
import { ArrowRight, ListChecks } from 'lucide-react'
import { deviceName, duration, num, useAction, useStudio, type Job } from './studio'
import { Button, Field, Modal, Notice, NumberField, Panel, Status } from './ui'
import { blocked } from './modelTools'

const keys: Record<string, string> = {lr:'Темп обучения',weight_decay:'Регуляризация весов',batch_size:'Микропакет',accumulation:'Накопление градиента'}
const scores: Record<string,string> = {val_loss:'Ошибка на проверке',loss:'Ошибка на обучении',tps:'Скорость, ток/с'}

export function Sweep({ job,close }: { job:Job,close:()=>void }) {
  const { state,submit,go } = useStudio()
  const { busy,run,error } = useAction()
  const { train,tokenizer,config,sources,base,checkpoint,limits } = job.params
  const [axis,setAxis] = useState('lr')
  const [metric,setMetric] = useState('val_loss')
  const [count,setCount] = useState(3)
  const [min,setMin] = useState(Math.max(1e-12, train.lr / 2))
  const [max,setMax] = useState(Math.min(1, train.lr * 2))
  const [steps,setSteps] = useState(Math.min(train.steps,100))
  const [minutes,setMinutes] = useState(15)
  const [created,setCreated] = useState<string[]>([])
  const [name,setName] = useState((job.name + ' · подбор').slice(0,100))
  const seconds = Math.floor(minutes * 60 / count)
  const integer = axis === 'batch_size' || axis === 'accumulation'
  const candidates = Array.from({length:Number.isInteger(count) && count >= 2 && count <= 8 ? count : 0},(_,index) => {
    const n = min + index * (max - min) / (count - 1)
    return integer ? Math.round(n) : Number(n.toPrecision(10))
  })
  const unavailable = blocked(train.device,state.hardware)
  const hasVal = sources.some((s:{id:string}) => state.items.find(item => item.id === s.id)?.meta.val > 0)
  const emptyValidation = metric === 'val_loss' && !hasVal
  const invalid = candidates.length !== new Set(candidates).size || !candidates.length || !(min < max) || seconds < 5
  const launch = () => run(async () => {
    const group = {id:crypto.randomUUID(),name,axis,metric,count,minutes}
    let last:string | undefined
    for (const [index,value] of candidates.entries()) {
      const current = await submit('train',name + ' · ' + (index+1) + '/' + count + ' · ' + axis + '=' + value,{
        ...(base && {base,checkpoint}),tokenizer,config,sources,limits,series:{...group,index,value},
        train:{...train,[axis]:value,steps,max_seconds:seconds,warmup_steps:Math.min(train.warmup_steps,Math.floor(steps/5)),
          eval_interval:Math.max(1,Math.floor(steps/4)),save_interval:steps,log_interval:1,sample_interval:0,prompts:[],
          sample_tokens:train.sample_tokens,auto_batch:false},
      },last ? {after:[last]} : {})
      last = current.id
      setCreated(prior => [...prior,current.id])
    }
    close()
    go('experiments',last)
  })
  return <Modal title="Подбор гиперпараметра" className="wide" onClose={() => { if (!busy) close() }} actions={
    created.length && error ? <Button onClick={() => go('queue',created.at(-1))}>Открыть очередь</Button> :
      <Button form="sweep" type="submit" variant="primary" busy={busy}
        disabled={!!unavailable || invalid || emptyValidation || !name.trim() || created.length > 0}>
        Поставить в очередь · {num(count)}
      </Button>
  }>
    <form className="stack" id="sweep" onSubmit={e => { e.preventDefault(); launch() }}>
      <Field label="Название серии"><input required value={name} maxLength={100} onChange={e => setName(e.target.value)}/></Field>
      <div className="grid2">
        <Field label="Изменяемый параметр"><select value={axis} onChange={e => {
          const key = e.target.value
          setAxis(key)
          const n = train[key]
          if (key === 'lr' || key === 'weight_decay') {
            setMin(n / 2)
            setMax(Math.min(1,n * 2 || .2))
          } else {
            setMin(1)
            setMax(Math.max(3,n))
          }
        }}>
          {Object.entries(keys).map(([key,title]) => <option value={key} key={key}>{title}</option>)}
        </select></Field>
        <Field label="Критерий сравнения"><select value={metric} onChange={e => setMetric(e.target.value)}>
          {Object.entries(scores).map(([key,title]) => <option key={key} value={key}>{title}</option>)}
        </select></Field>
        <NumberField label="От" min={integer ? 1 : axis === 'lr' ? 1e-12 : 0} max={integer ? 65536 : 1} step={integer ? 1 : 'any'} value={min} onChange={setMin}/>
        <NumberField label="До" min={integer ? 1 : 1e-12} max={integer ? 65536 : 1} step={integer ? 1 : 'any'} value={max} onChange={setMax}/>
      </div>
      <div className="grid3">
        <NumberField label="Экспериментов" min={2} max={8} value={count} onChange={setCount}/>
        <NumberField label="Шагов на запуск" min={1} max={10000} value={steps} onChange={setSteps}/>
        <NumberField label="Общий бюджет, мин" min={1} max={1440} value={minutes} onChange={setMinutes}/>
      </div>
      <div className="secondary">{deviceName(train.device)} · до {duration(seconds)} обучения на вариант · {candidates.map(n => num(n,12)).join(' → ')}</div>
      <small>Параметр меняется равномерно. Контрольные ответы отключены, разогрев ограничен первой пятой шагов, проверка примерно раз в четверть запуска. Остальные ограничения скопированы из эксперимента. Загрузка и запись точек занимают дополнительное время.</small>
      <small>Задания выполнятся последовательно. Если предыдущее не завершится успешно, проверьте зависимости следующих заданий в очереди.</small>
      {invalid && <Notice tone="warn">Выберите возрастающий диапазон с разными значениями для каждого запуска.</Notice>}
      {unavailable && <Notice tone="warn">{unavailable}</Notice>}
      {emptyValidation && <Notice tone="warn">В выбранных наборах нет проверочных документов. Для оценки переноса на новые данные нужна отдельная выборка.</Notice>}
      {created.length > 0 && <Notice>В очередь добавлено {created.length} из {count}.</Notice>}
      {error && <Notice tone="error">{error}</Notice>}
    </form>
  </Modal>
}

export function SweepSummary({ job }: {job:Job}) {
  const {state,go} = useStudio()
  const {id,metric,axis,name} = job.params.series
  const members = state.jobs.filter(row => row.params.series?.id === id).sort((a,b) => a.params.series.index - b.params.series.index)
  const score = (row:Job) => row.latest?.[metric] ?? row.result?.metrics?.[metric]
  const ranked = members.filter(row => row.status === 'completed' && Number.isFinite(score(row)))
    .sort((a,b) => (score(a)-score(b)) * (metric === 'tps' ? -1 : 1))
  const best = ranked[0]
  return <Panel title={name} actions={<Button icon={ListChecks} onClick={() => go('queue',job.id)}>Очередь</Button>}>
    <div className="stack">
      <div className="table-wrap"><table>
        <thead><tr><th>{keys[axis]}</th><th>Состояние</th><th>Шаги</th><th>{scores[metric]}</th><th>Ссылка</th></tr></thead>
        <tbody>{members.map(row => <tr key={row.id}>
          <td className="mono">{num(row.params.series.value,12)}</td><td><Status value={row.status}/></td><td>{num(row.latest?.step)}</td>
          <td className={best?.id === row.id ? 'positive' : ''}>{num(score(row),5)}</td>
          <td><Button variant="ghost" onClick={() => go('experiments',row.id)}>Открыть<ArrowRight/></Button></td>
        </tr>)}</tbody>
      </table></div>
      {best && ranked.length > 1 && <p>Среди завершённых запусков {metric === 'tps' ? 'максимум' : 'минимум'} по показателю «{scores[metric]}» при {keys[axis].toLowerCase()} = {num(best.params.series.value,12)}.</p>}
      <small>Сравнивается последнее измерение на финальном шаге. Разное число шагов ограничивает сопоставимость. Результаты без значения исключены.
        {metric === 'loss' && ' Ошибка на обучении не характеризует качество на новых данных.'}</small>
    </div>
  </Panel>
}
