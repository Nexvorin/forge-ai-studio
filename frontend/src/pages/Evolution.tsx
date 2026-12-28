import { useState } from 'react'
import { ArrowRight, Blend, GitBranch, MessageSquare } from 'lucide-react'
import { dateTime, duration, num, setupTarget, useStudio, type Dict, type History, type Job } from '../studio'
import { Button, CopyButton, Empty, Field, Loading, Notice, Page, Panel, Readings, Reveal } from '../ui'
import { Rating, visibleText } from '../Generation'
import { useHistory } from '../runs'
import '../evolution.css'

const label = (s: Dict) => s.step === 0 ? 'До обучения' : 'Шаг ' + num(s.step) + ' · ' + duration(s.elapsed)
const version = (sample: Dict, history?: History) => history?.checkpoints.find(cp => cp.path === sample.checkpoint)
const ordered = (history:History | undefined, prompt:string) => (history?.samples || []).filter(row => row.prompt === prompt).sort((a,b) => a.step - b.step)
const getModel = (job:Job) => job.result.item_id || job.params.output_id

function Sample({ samples, value, onChange, job, history, rating }: {
  samples:Dict[],value:Dict,onChange:(id:string)=>void,job:Job,history?:History,rating:()=>void
}) {
  const { go } = useStudio()
  const checkpoint = version(value,history)
  const model = getModel(job)
  const target = model + '/' + checkpoint?.name
  return <Panel className="stack">
    <Field label={job.name}>
      <select value={value.id} onChange={e => onChange(e.target.value)}>
        {samples.map(s => <option key={s.id} value={s.id}>{label(s)}</option>)}
      </select>
    </Field>
    <div className="evolution-response">{value.text ? visibleText(value.text) : <small>Ответ не содержит текста.</small>}</div>
    <div className="split">
      <Rating key={value.id} id={value.id} score={value.score} onChange={rating}/>
      <CopyButton text={value.text}/>
    </div>
    <hr/>
    <Readings rows={[
      ['Обработано токенов',num(value.tokens)], ['Ошибка обучения',num(value.loss,4)],
      ['Время обучения',duration(value.elapsed)], ['Сохранено',dateTime(value.time)],
    ]}/>
    <details className="fold"><summary>Параметры генерации</summary>
      <Readings rows={[
        ['Температура',num(value.options?.temperature,3)], ['Top-P',num(value.options?.top_p,3)],
        ['Top-K',num(value.options?.top_k)], ['Ограничение токенов',num(value.options?.max_tokens)],
        ['Начальное число',num(value.options?.seed)], ['Устройство',value.options?.device?.toUpperCase()],
      ]}/>
    </details>
    {checkpoint && model ? <div className="row">
      <Button icon={MessageSquare} onClick={() => go('chat',target)}>В чат</Button>
      <Button icon={GitBranch} onClick={() => go('tune',target)}>Создать ветку</Button>
      <Reveal path={checkpoint.path}/>
    </div> : <small>Сохранён сам ответ. Веса этого шага недоступны.</small>}
  </Panel>
}

function Compare({ job,others }: {job:Job,others:Job[]}) {
  const {go} = useStudio()
  const left = useHistory(job,40)
  const [next,setNext] = useState('')
  const other = others.find(row => row.id === next)
  const compare = useHistory(other,40)
  const [query,setQuery] = useState('')
  const [from,setFrom] = useState('')
  const [to,setTo] = useState('')
  const prompts = [...new Set<string>(left.data?.samples.map(row => row.prompt))]
  const prompt = query || prompts[0] || ''
  const a = ordered(left.data,prompt)
  const b = other ? ordered(compare.data,prompt) : a
  const start = a.find(s => s.id === from) || a[0]
  const finish = b.find(s => s.id === to) || b.at(-1)
  const ca = start && version(start,left.data)
  const cb = finish && version(finish,other ? compare.data : left.data)
  const same = !other && finish && finish.id === start?.id
  const canTest = ca && cb && !same
  if (left.loading) return <Loading/>
  if (left.error) return <Notice tone="error">{left.error}</Notice>
  if (!prompts.length) return <Panel><Empty icon={GitBranch} title="Контрольных ответов пока нет"
    actions={<Button onClick={() => go(...setupTarget(job))}>Настроить новый запуск</Button>}>
    Добавьте вопросы в «Контрольные запросы для эволюции». Измерения появятся после начала обучения.
  </Empty></Panel>
  const candidates = others.filter(row => row.id !== job.id && row.params.train?.prompts?.includes(prompt))
  return <>
    <Panel>
      <div className="stack">
        <div className="grid2">
          <Field label="Контрольный вопрос">
            <select value={prompt} onChange={e => { setQuery(e.target.value); setNext(''); setFrom(''); setTo('') }}>
              {prompts.map(text => <option key={text} value={text}>{text}</option>)}
            </select>
          </Field>
          <Field label="Сравнить с экспериментом" hint="Доступны запуски с тем же вопросом.">
            <select value={next} onChange={e => { setNext(e.target.value); setTo('') }}>
              <option value="">В пределах этого запуска</option>
              {candidates.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
            </select>
          </Field>
        </div>
        <h2 className="prompt-title">{prompt}</h2>
        {!other && a.length > 1 && <div className="timeline" role="group" aria-label="Выбрать правый ответ">
          {a.map(s => <button type="button" key={s.id} aria-pressed={finish?.id === s.id} onClick={() => setTo(s.id)}>
            <small>{s.step === 0 ? 'Старт' : duration(s.elapsed)}</small>
            <strong>Шаг {num(s.step)}</strong>
            <small>{s.score ? 'Оценка ' + num(s.score) + ' / 5' : 'Без оценки'}</small>
          </button>)}
        </div>}
        {canTest && <div className="row">
          <Button icon={Blend} onClick={() => go('test',[getModel(job),ca.name,getModel(other || job),cb.name].join('/'))}>
            Сравнить эти версии на арене
          </Button>
        </div>}
      </div>
    </Panel>
    {compare.error && <Notice tone="error">{compare.error}</Notice>}
    {finish && start && JSON.stringify(start.options) !== JSON.stringify(finish.options) &&
      <Notice tone="warn">Параметры генерации различаются. Изменение текста может зависеть и от способа выборки.</Notice>}
    <div className="grid2 evolution-grid">
      {start && <Sample samples={a} value={start} onChange={setFrom} job={job} history={left.data} rating={left.reload}/>}
      {compare.loading ? <Loading/> : finish && (!same || a.length > 1) ?
        <Sample samples={b} value={finish} onChange={setTo} job={other || job} history={other ? compare.data : left.data} rating={other ? compare.reload : left.reload}/> :
        <Empty title="Нет второго ответа">Выберите другой эксперимент или дождитесь следующего контрольного шага.</Empty>}
    </div>
    <small>Записи создаются во время обучения с зафиксированными параметрами. Управляющие символы показаны в записи \xNN, при копировании сохраняется исходный текст.</small>
  </>
}

export default function Evolution() {
  const { state,target,go } = useStudio()
  const jobs = state.jobs.filter(row => row.kind === 'train')
  const job = jobs.find(row => row.id === target) || jobs.find(row => row.params.train?.prompts?.length) || jobs[0]
  return <Page title="Эволюция модели" actions={job && <>
    <select aria-label="Эксперимент" className="run-select" value={job.id} onChange={e => go('evolution',e.target.value)}>
      {jobs.map(row => <option key={row.id} value={row.id}>{row.name}</option>)}
    </select>
    <Button onClick={() => go('train',job.id)}>К обучению<ArrowRight/></Button>
  </>}>
    {job ? <Compare job={job} others={jobs}/> : <Empty icon={GitBranch} title="Нужен запуск с контрольными вопросами"
      actions={<Button variant="primary" onClick={() => go('create')}>Создать модель</Button>}>
      Укажите вопросы перед обучением, чтобы сравнить реальные ответы начальной модели и сохранённых версий.
    </Empty>}
  </Page>
}
