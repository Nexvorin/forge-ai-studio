import { useState } from 'react'
import { ArrowRight, BookOpen, FileText, MessageSquare, Plus, RefreshCcw, Search, X } from 'lucide-react'
import { api, byKind, dateTime, num, trained, useAction, useStudio, type Dict, type Item } from '../studio'
import { Button, CopyButton, Empty, Field, ItemField, JobProgress, Notice, NumberField, Page, Panel, PathInput, Readings, Reveal, Toggle } from '../ui'
import { RecordActions } from '../modelTools'
import { DocumentModal } from '../documents'
import { ScheduleFields } from '../runs'
import type { Schedule } from '../studio'

const modes: Record<string,string> = { hybrid:'Гибридный', text:'Полнотекстовый', vector:'Векторный' }
const available = (item:Item) => item.kind === 'dataset' && !item.meta.review_required

function IndexEditor({ dataset,previous,remove,close }: {
  dataset?:Item, previous?:Item, remove?:number[], close?:()=>void
}) {
  const {state,go,submit} = useStudio()
  const [id,setId] = useState(dataset?.id || state.items.find(available)?.id || '')
  const source = state.items.find(row => row.id === id)
  const start = previous?.meta
  const [name,setName] = useState((previous ? previous.name + ' · версия' : source?.name || 'База знаний').slice(0,160))
  const [size,setSize] = useState(start?.chunk_size || 800)
  const [overlap,setOverlap] = useState(start?.overlap ?? 100)
  const [mode,setMode] = useState(start?.mode || 'hybrid')
  const [model,setModel] = useState(start?.embedding_model || '')
  const [exclude,setExclude] = useState(() => [...new Set([...(start?.exclude || []),...(remove || [])])].join(', '))
  const [schedule,setSchedule] = useState<Schedule>({})
  const [task,setTask] = useState('')
  const {run,busy,error} = useAction()
  if (!id) return <Panel><Empty title="Добавьте документы в библиотеку" icon={BookOpen}
    actions={<><Button variant="primary" onClick={() => go('prepare')}>Обработать файлы</Button>
      <Button onClick={() => go('search')}>Найти данные</Button></>}>
    Подготовьте PDF, текст, заметки или код. Поиск выполняется локально. Синтетические записи сначала нужно проверить.
  </Empty></Panel>
  const create = () => run(async () => {
    const skipped = exclude.split(/[,\s]+/).filter(Boolean).map(Number)
    if (skipped.some(n => !Number.isSafeInteger(n) || n < 1)) throw new Error('Укажите положительные номера документов через запятую.')
    const task = await submit('build_index',name,{
      dataset:id,options:{ chunk_size:size,overlap,mode,exclude:skipped,...(mode !== 'text' && model.trim() && {embedding_model:model.trim()}) },
    },schedule)
    setTask(task.id)
  })
  return <div className="columns">
    <Panel title={previous ? 'Новая версия индекса' : 'Новый индекс'} actions={close && <Button icon={X} title="Закрыть редактор" variant="ghost" onClick={close}/>}>
      <form className="stack" onSubmit={e => { e.preventDefault(); create() }}>
        <div className="grid2">
          <Field label="Название базы"><input required value={name} maxLength={160} onChange={e => setName(e.target.value)}/></Field>
          <ItemField label="Датасет" kind="dataset" value={id} onChange={next => { setId(next); setExclude('') }} filter={available}/>
          <NumberField label="Размер фрагмента" value={size} min={32} max={8192} onChange={setSize} hint="От 32 до 8 192 символов"/>
          <NumberField label="Перекрытие" value={overlap} min={0} max={Math.floor(size*.8)} onChange={setOverlap} hint="Символов в соседних фрагментах, до 80 % размера"/>
        </div>
        <Field label="Способ поиска" hint="Этот способ применяется и при поиске в чате.">
          <select value={mode} onChange={e => setMode(e.target.value)}>
            {Object.entries(modes).map(([key,label]) => <option key={key} value={key}>{label}</option>)}
          </select>
        </Field>
        {mode !== 'text' && <div className="stack tight">
          <PathInput label="Локальная модель BERT" kind="folder" value={model} onChange={setModel} placeholder="Без модели · триграммы"/>
          <small>Нужны config.json, model.safetensors и tokenizer.json. Модель работает на CPU. Если путь пустой, поиск сравнит пересечения троек символов.</small>
        </div>}
        <Field label="Исключить документы" hint="Укажите идентификаторы через запятую. Старая база и исходные материалы сохранятся.">
          <input value={exclude} onChange={e => setExclude(e.target.value)}/>
        </Field>
        <details className="fold"><summary>Добавить в расписание</summary><ScheduleFields value={schedule} set={setSchedule}/></details>
        {error && <Notice tone="error">{error}</Notice>}
        <div className="row">
          <Button variant="primary" type="submit" icon={BookOpen} busy={busy} disabled={!name.trim() || !source}>Создать индекс</Button>
          <Button variant="ghost" onClick={() => go('prepare')}>Обработать другие файлы</Button>
        </div>
        <JobProgress id={task} action={item => <Button onClick={() => go('knowledge', item.id)}>Проверить поиск<ArrowRight/></Button>}/>
      </form>
    </Panel>
    <Panel title="Как устроен поиск">
      <div className="stack secondary">
        <p>Полнотекстовый поиск SQLite FTS5 ищет слова и их начала. Он подходит для имён, терминов и кода.</p>
        <p>Векторный поиск сравнивает представления фрагментов. Сходство триграмм отражает написание, а способность искать по смыслу зависит от выбранной модели BERT.</p>
        <p>Гибридный поиск объединяет позиции в двух списках. Для каждого совпадения к баллу добавляется 1 / (60 + место).</p>
        {source && <Button onClick={() => go('datasets',id)}>Открыть датасет<ArrowRight/></Button>}
      </div>
    </Panel>
  </div>
}

function Inspect({ item, rebuild }: { item:Item, rebuild:(remove:number[])=>void }) {
  const {state,go} = useStudio()
  const [query,setQuery] = useState('')
  const [mode,setMode] = useState(item.meta.mode)
  const [limit,setLimit] = useState(5)
  const [source,setSource] = useState('')
  const [rerank,setRerank] = useState(false)
  const [result,setResult] = useState<{items:Dict[],mode:string,query:string}>()
  const [doc,setDoc] = useState<number>()
  const [omit,setOmit] = useState<number[]>([])
  const {busy,run,error} = useAction()
  const dataset = state.items.find(row => row.id === item.meta.dataset_id)
  const retrieve = () => run(async () => {
    setResult(undefined)
    const data = await api('retrieve',{ knowledge:item.id, query, options:{mode,limit,source:source.trim(),rerank} })
    setResult({items:data.items,mode:data.mode,query})
  })
  return <div className="columns">
    <div className="stack">
      <Panel title="Проверка поиска">
        <form className="stack" onSubmit={e => { e.preventDefault(); retrieve() }}>
          <div className="row">
            <input className="grow" aria-label="Запрос к базе знаний" type="search" placeholder="Что найти в документах?" maxLength={8192} required value={query} onChange={e => setQuery(e.target.value)}/>
            <Button type="submit" variant="primary" icon={Search} busy={busy} disabled={!query.trim()}>Найти</Button>
          </div>
          <details><summary>Фильтры и порядок выдачи</summary>
            <div className="stack">
              <div className="grid2">
                <Field label="Поиск"><select value={mode} onChange={e => setMode(e.target.value)}>
                  {Object.entries(modes).filter(([key]) => key === 'text' || item.meta.embedding).map(([key,label]) => <option key={key} value={key}>{label}</option>)}
                </select></Field>
                <NumberField label="До фрагментов" value={limit} min={1} max={50} onChange={setLimit}/>
              </div>
              <Field label="Точное имя источника" hint="Можно выбрать источник в найденном фрагменте."><input value={source} onChange={e => setSource(e.target.value)}/></Field>
              <Toggle checked={rerank} onChange={setRerank}>Повысить балл с учётом доли совпавших слов</Toggle>
            </div>
          </details>
          {error && <Notice tone="error">{error}</Notice>}
        </form>
      </Panel>
      {result && <div className="split"><h2>{modes[result.mode]} поиск · {num(result.items.length)}</h2>
        <small>По запросу «{result.query}»</small></div>}
      {result && !result.items.length && <Empty title="Совпадений нет">Измените запрос или сбросьте фильтр по источнику.</Empty>}
      {!!result?.items.length && <small>Балл ранжирует найденные фрагменты по месту в выдаче. Он не оценивает достоверность текста.</small>}
      {result?.items.map((match,index) => <Panel key={match.id} title={'№ ' + (index+1) + ' · документ ' + match.doc_id}
        actions={<><small>Балл {num(match.score,5)}</small><CopyButton text={match.text}/></>}>
        <div className="stack">
          <div style={{whiteSpace:'pre-wrap'}}>{match.text}</div>
          <small>{match.source} · символы {num(match.start)}–{num(match.end)}</small>
          <div className="row">
            {dataset && <Button icon={FileText} onClick={() => setDoc(match.doc_id)}>Открыть документ</Button>}
            <Button variant="ghost" onClick={() => setSource(match.source)}>Только этот источник</Button>
            <Toggle checked={omit.includes(match.doc_id)} onChange={value => setOmit(value ? [...omit,match.doc_id] : omit.filter(id => id !== match.doc_id))}>Исключить документ</Toggle>
          </div>
        </div>
      </Panel>)}
      {omit.length > 0 && <Button icon={RefreshCcw} onClick={() => rebuild(omit)}>Обновить индекс без выбранных документов ({omit.length})</Button>}
      {doc != null && dataset && <DocumentModal dataset={dataset.id} id={doc} onClose={() => setDoc(undefined)}/>}
    </div>
    <Panel title="Об индексе" actions={<RecordActions record={item}/>}>
      <div className="stack">
        <Readings rows={[
          ['Создан',dateTime(item.created)], ['Документы',num(item.meta.documents)], ['Фрагменты',num(item.meta.chunks)],
          ['Размер / перекрытие',num(item.meta.chunk_size) + ' / ' + num(item.meta.overlap)],
          ['Поиск по умолчанию',modes[item.meta.mode]], ['Векторы',item.meta.embedding || 'Отключены'],
        ]}/>
        {item.notes && <p className="secondary">{item.notes}</p>}
        {dataset && <button className="text-link" onClick={() => go('datasets',dataset.id)}>{dataset.name}</button>}
        <small>В чате выбранная база добавляет подходящие фрагменты к вопросу в пределах контекста. Веса модели не изменяются.</small>
        <Button icon={MessageSquare} onClick={() => go('chat',item.id)} disabled={!state.items.some(trained)}>Открыть чат с базой</Button>
        {!state.items.some(trained) && <button className="text-link" onClick={() => go('models')}>Добавить модель для чата</button>}
        <Button icon={RefreshCcw} onClick={() => rebuild(omit)}>Обновить индекс</Button>
        <Reveal path={item.path} label="Показать в проводнике"/>
      </div>
    </Panel>
  </div>
}

export default function Knowledge() {
  const { state,go,target } = useStudio()
  const indexes = byKind(state.items,'knowledge')
  const index = indexes.find(row => row.id === target) || indexes[0]
  const source = state.items.find(row => row.id === target && available(row))
  const [creating,setCreating] = useState(!index || !!source)
  const [remove,setRemove] = useState<number[]>()
  const previous = remove ? index : undefined
  return <Page title="База знаний" actions={<>
    {indexes.length > 0 && !creating && <select aria-label="Индекс" className="run-select" value={index.id} onChange={e => go('knowledge',e.target.value)}>
      {indexes.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
    </select>}
    {!creating && <Button icon={Plus} onClick={() => { setRemove(undefined); setCreating(true) }}>Создать базу</Button>}
  </>}>
    {creating || !index ? <IndexEditor previous={previous} remove={remove}
      dataset={source || state.items.find(item => item.id === previous?.meta.dataset_id)}
      close={index ? () => setCreating(false) : undefined}/> :
      <Inspect item={index} rebuild={ids => { setRemove(ids); setCreating(true) }}/>}
  </Page>
}
