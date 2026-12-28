import { useState } from 'react'
import { ChevronRight, FilePlus2, Play, Save } from 'lucide-react'
import { active, api, byKind, dateTime, exportText, num, units, useAction, useStudio, type Dict, type Item, type Job } from './studio'
import { Button, Empty, Field, JobProgress, Modal, Notice, Panel, Readings, Toggle } from './ui'
import { visibleText } from './Generation'
import { RecordActions } from './modelTools'
import { ScheduleFields } from './runs'
import type { Schedule } from './studio'

type Case = {category:string,prompt:string,expected?:string}
const examples:Case[] = [
  { category:'Русский язык',prompt:'Дай синоним слова «поспешно» и составь с ним короткую фразу.' },
  { category:'Грамматика',prompt:'Вставь пропущенное слово и ответь только им. На столе лежало пять красных … (яблоко).',expected:'яблок' },
  { category:'Продолжение текста',prompt:'Продолжи одним предложением. За окном погасли фонари, и вдруг…' },
  { category:'Понимание текста',prompt:'У Иры был красный карандаш, у Петра зелёный. Кто взял зелёный карандаш, если каждый взял свой? Только имя.',expected:'Пётр' },
  { category:'Инструкции',prompt:'Напиши ровно слово «море» без кавычек и знаков препинания.',expected:'море' },
  { category:'Арифметика',prompt:'Сколько будет 17 + 28? Ответь только числом.',expected:'45' },
  { category:'Физика',prompt:'Объясни, почему на внешней поверхности холодного стакана в тёплой комнате появляются капли.' },
  { category:'Логика',prompt:'Все кедры — деревья. Некоторые деревья вечнозелёные. Следует ли только из этих условий, что все кедры вечнозелёные? Ответь да или нет.',expected:'нет' },
  { category:'Программирование',prompt:'Напиши функцию Python для удаления повторов из списка с сохранением порядка первого появления.' },
  { category:'Контекст',prompt:'Запомни код КЛЁН. Гроза прошла к вечеру. На тропе блестели лужи. Утром снова выглянуло солнце. Какой код был в начале? Верни только его.',expected:'КЛЁН' },
  { category:'Повторы',prompt:'Назови пять разных деревьев. Не повторяй слова.' },
  { category:'Диалог',prompt:'Я начинаю учиться рисовать. Задай мне один уточняющий вопрос, чтобы подобрать первое упражнение.' },
]
const encode = (rows:Case[]) => rows.map(row => JSON.stringify(row)).join('\n')
function parseCases(data:string) {
  const lines = data.split(/\r?\n/).filter(line => line.trim())
  if (!lines.length || lines.length > 500) throw new Error('Нужно от одного до 500 вопросов.')
  return lines.map((line,i) => {
    if (!line.trimStart().startsWith('{')) return {prompt:line.trim(),category:'Общее'}
    let entry:Case
    try { entry = JSON.parse(line) } catch { throw new Error('Ошибочный JSON в строке ' + (i+1) + '.') }
    if (!entry || typeof entry.prompt !== 'string' || !entry.prompt.trim() ||
      (entry.expected != null && typeof entry.expected !== 'string') ||
      (entry.category != null && typeof entry.category !== 'string')) throw new Error('Проверьте поля вопроса в строке ' + (i+1) + '.')
    return entry
  })
}

function SuiteEditor({ start,close,select }: {start?:Item,close:()=>void,select:(id:string)=>void}) {
  const {refresh} = useStudio()
  const {busy,run,error} = useAction()
  const [name,setName] = useState(start ? (start.name + ' · версия').slice(0,160) : 'Контрольные вопросы')
  const [content,setContent] = useState(start ? encode(start.meta.cases) : '')
  return <Modal title="Новый тестовый набор" className="wide" onClose={close}
    actions={<Button icon={Save} variant="primary" disabled={!name.trim() || !content.trim()} busy={busy}
      onClick={() => run(async () => {
        const cases = parseCases(content)
        const item = await api<Item>('suite',{name,cases})
        await refresh()
        select(item.id)
        close()
      })}>Сохранить набор</Button>}>
    <div className="stack">
      <Field label="Название"><input data-focus value={name} maxLength={160} onChange={e => setName(e.target.value)}/></Field>
      <div className="split">
        <small>По вопросу или объекту JSON на строку. До 500 записей.</small>
        <Button variant="ghost" onClick={() => setContent(encode(examples))}>Вставить 12 примеров</Button>
      </div>
      <Field label="Вопросы" hint="В JSON обязательна строка prompt. Поле expected задаёт точный ответ, category — категорию.">
        <textarea rows={10} value={content} placeholder='{"prompt":"Сколько будет два плюс два? Только число.","expected":"4","category":"Счёт"}'
          onChange={e => setContent(e.target.value)}/>
      </Field>
      <small>Держите тестовые вопросы отдельно от данных обучения. Примеры помогают проверить работу интерфейса и не образуют стандартного бенчмарка.</small>
      {error && <Notice tone="error">{error}</Notice>}
    </div>
  </Modal>
}

const checkpointLabel = (key:string) => key === 'best' ? 'лучшая' : !key || key === 'last' ? 'последняя' : key
const exactScore = (result:Dict) => result.exact == null ? 'Без эталонов' : units(result.exact*100,'%',2)

export function ArenaTests({answers}:{answers:Dict[]}) {
  const {state,go} = useStudio()
  const [selected,setSelected] = useState('')
  const jobs = state.jobs.filter(j => j.kind === 'evaluate' && j.status === 'completed' && answers.some(a =>
    a.model === j.params.model && (a.checkpoint || 'last') === (j.params.checkpoint || 'last')))
  const suites = byKind(state.items,'suite').filter(s => jobs.some(j => j.params.suite === s.id))
  const suite = suites.find(s => s.id === selected) || suites[0]
  if (!suite) return <small>Для сопоставления результатов запустите «Автотесты» для этих версий на одном наборе.</small>
  return <Panel title="Проверки этих моделей">
    <div className="stack">
      <select aria-label="Набор в сравнении" value={suite.id} onChange={e => setSelected(e.target.value)}>
        {suites.map(s => <option key={s.id} value={s.id}>{s.name}</option>)}
      </select>
      {answers.map((a,i) => {
        const latest = jobs.find(j => j.params.suite === suite.id && a.model === j.params.model &&
          (a.checkpoint || 'last') === (j.params.checkpoint || 'last'))
        const name = state.items.find(item => item.id === a.model)?.name
        return <div className="split" key={a.id}>
          <span>{i+1}. {name || 'Модель недоступна'} · {checkpointLabel(a.checkpoint)}</span>
          {latest ? <button type="button" className="text-link" onClick={() => go('test',latest.id)}>
            {exactScore(latest.result)} · {dateTime(latest.ended)}<ChevronRight/>
          </button> : <small>Нет результатов</small>}
        </div>
      })}
      <small>Показана последняя завершённая проверка по выбранному набору и названию версии. «Последняя» и «лучшая» могут измениться при продолжении обучения. Параметры генерации смотрите в самих проверках.</small>
    </div>
  </Panel>
}

function ComparedAnswer({title,row}:{title?:string,row:Dict}) {
  return <div className="stack tight">
    {title && <strong>{title}</strong>}
    <p style={{whiteSpace:'pre-wrap'}}>{visibleText(row.text) || 'Ответ не содержит текста.'}</p>
    <small>{row.exact != null && (row.exact ? 'Совпало · ' : 'Не совпало · ')}
      Повторяемость · {row.repetition == null ? 'нет данных' : units(row.repetition*100,'%',2)} · {units(row.tps,'ток/с',1)} · первый токен {units(row.ttft_ms,'мс',2)}</small>
  </div>
}

function Results({job}:{job:Job}) {
  const {state,toast,go} = useStudio()
  const {run} = useAction()
  const result = job.result
  const [onlyMiss,setOnlyMiss] = useState(false)
  const [category,setCategory] = useState('')
  const [comparison,setComparison] = useState('')
  const cases:Dict[] = result.cases || []
  const others = state.jobs.filter(j => j.id !== job.id && j.kind === 'evaluate' && j.status === 'completed' &&
    j.params.suite === job.params.suite && j.result.cases?.length === cases.length &&
    cases.every((c,i) => c.prompt === j.result.cases[i].prompt))
  const old = others.find(o => o.id === comparison)
  const chosen = cases.map((row,i) => ({row,previous:old?.result.cases[i]})).filter(({row,previous}) =>
    (!onlyMiss || row.exact === false || previous?.exact === false) && (!category || row.category === category))
  const types = [...new Set(cases.map(row => row.category))]
  const byId = (id:string) => state.items.find(row => row.id === id)?.name || 'Недоступно'
  const label = (j:Job) => byId(j.params.model) + ' · ' + checkpointLabel(j.params.checkpoint) + ' · ' + dateTime(j.created)
  return <Panel title={'Ответы · ' + byId(job.params.model)} actions={<Button onClick={() => run(async () => {
    if (await exportText('forge-evaluation.json',JSON.stringify({params:job.params,result},null,2),'application/json')) toast('Результаты сохранены')
  })}>Сохранить JSON</Button>}>
    <div className="stack">
      <small>{byId(job.params.suite)} · {checkpointLabel(job.params.checkpoint)} · {dateTime(job.created)} · обращений к модели {num(cases.length)}</small>
      <Readings rows={[
        ['Вопросы с эталоном',num(result.checked)],['Точные совпадения',exactScore(result)],
      ]}/>
      {others.length > 0 && <Field label="Сравнить на этом наборе">
        <select value={comparison} onChange={e => setComparison(e.target.value)}>
          <option value="">Без сравнения</option>
          {others.map(o => <option key={o.id} value={o.id}>{label(o)}</option>)}
        </select>
      </Field>}
      {old && <>
        <Readings rows={[[label(old),exactScore(old.result)]]}/>
        {JSON.stringify(job.params.options) !== JSON.stringify(old.params.options) &&
          <Notice tone="warn">Параметры генерации отличаются. Это может повлиять на сравнение.</Notice>}
      </>}
      <small>Точный ответ проверяется целиком без учёта регистра и пробелов по краям. Повторяемость — доля повторных троек слов, без регистра и пунктуации. Для текстов короче трёх слов она не вычисляется.</small>
      <div className="split">
        <select className="short-select" aria-label="Категория вопросов" value={category} onChange={e => setCategory(e.target.value)}>
          <option value="">Все категории</option>
          {types.map(name => <option key={name} value={name}>{name}</option>)}
        </select>
        <Toggle checked={onlyMiss} onChange={setOnlyMiss}>Только несовпадения с эталоном</Toggle>
      </div>
      {chosen.length ? chosen.map(({row,previous},i) =>
        <details className="fold" key={i + row.prompt}>
          <summary>{row.category} · <span className={row.exact == null ? 'muted' : row.exact ? 'positive':'warning'}>
            {row.exact == null ? 'Без эталона' : row.exact ? 'Совпало' : 'Не совпало'}</span> · {row.prompt}</summary>
          <div className="stack">
            {row.expected && <small>Эталон · {row.expected}</small>}
            <div className={previous ? 'grid2' : ''}>
              <ComparedAnswer title={old ? label(job) : undefined} row={row}/>
              {old && previous && <ComparedAnswer title={label(old)} row={previous}/>}
            </div>
          </div>
        </details>
      ) : <small>Нет ответов с указанными условиями.</small>}
      <Button onClick={() => go('queue',job.id)}>Параметры задания<ChevronRight/></Button>
    </div>
  </Panel>
}

export default function TestSuite({ model,checkpoint,options,target,disabled }: {
  model:Item,checkpoint:string,options:Dict,target?:Job,disabled?:boolean
}) {
  const {state,target:id,submit} = useStudio()
  const suites = byKind(state.items,'suite')
  const [selected,setSelected] = useState(target?.params.suite || id)
  const suite = suites.find(i => i.id === selected) || suites[0]
  const [edit,setEdit] = useState<'new'|'copy'>()
  const [schedule,setSchedule] = useState<Schedule>({})
  const [jobId,setJobId] = useState(target?.id)
  const job = state.jobs.find(row => row.id === jobId)
  const { run,busy,error } = useAction()
  return <div className="stack">
    <Panel title="Тестовые вопросы" actions={<Button icon={FilePlus2} onClick={() => setEdit('new')}>Новый набор</Button>}>
      <div className="stack">
        {suite ? <>
          <div className="row">
            <select className="grow" aria-label="Тестовый набор" value={suite.id} onChange={e => setSelected(e.target.value)}>
              {suites.map(row => <option key={row.id} value={row.id}>{row.name} · {row.meta.cases.length}</option>)}
            </select>
            <RecordActions record={suite}/>
          </div>
          <details>
            <summary>Проверить состав набора</summary>
            <ol>{suite.meta.cases.map((row:Case,i:number) => <li key={i}>{row.prompt} <small>{row.expected && ' · ' + row.expected}</small></li>)}</ol>
            <Button onClick={() => setEdit('copy')}>Изменить в новой версии</Button>
          </details>
          <small>До {num(suite.meta.cases.length * options.max_tokens)} новых токенов. Это отдельная проверка, веса модели останутся без изменений.</small>
          <details className="fold"><summary>Добавить в расписание</summary><ScheduleFields value={schedule} set={setSchedule}/></details>
          <div className="row">
            <Button variant="primary" icon={Play} busy={busy} disabled={disabled || !!(job && active(job))} onClick={() => run(async () => {
              const task = await submit('evaluate','Проверка · ' + model.name.slice(0,145),{model:model.id,checkpoint,options,suite:suite.id},schedule)
              setJobId(task.id)
            })}>Запустить тест</Button>
          </div>
        </> : <Empty title="Подготовьте вопросы для проверки"
          actions={<Button onClick={() => setEdit('new')}>Добавить вопросы</Button>}>
          Запишите собственные вопросы или используйте 12 примеров для проверки арифметики, языка, логики и других задач.
        </Empty>}
        {error && <Notice tone="error">{error}</Notice>}
        <JobProgress id={job?.id}/>
      </div>
    </Panel>
    {job?.result.cases && <Results key={job.id} job={job}/>}
    {edit && <SuiteEditor start={edit === 'copy' ? suite : undefined} select={setSelected} close={() => setEdit(undefined)}/>}
  </div>
}
