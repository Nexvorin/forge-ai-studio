import { useState } from 'react'
import { BookOpen, Check, Download, FilePlus2, Files, ListFilter, Pencil, Replace, TextCursorInput, X } from 'lucide-react'
import { ModuleShelf } from '../reforge/projects'
import { byKind, bytes, dateTime, num, useAction, useQuery, useStudio, type Dict, type Item } from '../studio'
import { Button, EditDetails, Empty, Field, ItemField, JobProgress, Loading, Modal, Notice, Page, Panel, Readings, Reveal, Toggle } from '../ui'
import { DocumentModal, kinds, splits, type DocumentList } from '../documents'
import '../corpus.css'

function Stats({ item }: { item: Item }) {
  const { state, go } = useStudio()
  const [compare, setCompare] = useState(item.meta.dataset_id || '')
  const other = state.items.find(i => i.id === compare)
  const meta = item.meta
  const rows: Record<string, string> = { count: 'Документы', train: 'Обучение', val: 'Проверка', test: 'Тест', chats: 'Диалоги', preferences: 'Предпочтения', chars: 'Символы', words: 'Слова' }
  return <div className="stack">
    <div className="grid2">
      <div className="stack">
        <ItemField label="Сравнить с версией" kind="dataset" optional="Не сравнивать" filter={i => i.id !== item.id} value={compare} onChange={setCompare}/>
        <div className="table-wrap"><table><thead><tr><th>Показатель</th><th className="num">Выбрано</th>{other && <th className="num">Сравнение</th>}</tr></thead>
          <tbody>{Object.entries(rows).map(([key,label]) => <tr key={key}><td>{label}</td><td className="num">{num(meta[key])}</td>{other && <td className="num">{num(other.meta[key])}</td>}</tr>)}</tbody>
        </table></div>
        {other && <Button onClick={() => go('datasets', other.id)}>Открыть «{other.name}»</Button>}
      </div>
      <div className="stack">
        <Readings className="ruled" rows={[
          ['Дата создания', dateTime(item.created)], ['Объём источников', bytes(meta.bytes)],
          ['Проверено', num(meta.stats?.seen)], ['Дубликаты', num(meta.stats?.duplicates)],
          ['Похожие записи', num(meta.stats?.near_duplicates)], ['Отфильтровано', num(meta.stats?.filtered)],
          ['Помечено', num(meta.stats?.flagged)],
        ]}/>
        {item.notes && <p>{item.notes}</p>}
        <small>SHA-256 · {meta.dataset_hash}</small>
        {meta.inputs?.slice(0, 10).map((source: string) => <small key={source}>{source}</small>)}
        {meta.synthetic && <Notice>Синтетические данные. Сведения о генераторе доступны в документах.</Notice>}
      </div>
    </div>
  </div>
}

type Operation = 'replace'|'exclude'|'export'|'approve'
const titles = { replace: 'Массовая замена', exclude: 'Исключить записи', export: 'Экспорт датасета', approve: 'Одобрить примеры' }

function Browser({ item, id }: { item: Item, id: number }) {
  const { submit, toast } = useStudio()
  const [query, setQuery] = useState('')
  const [filters, setFilters] = useState<Dict>({})
  const [offset, setOffset] = useState(0)
  const [selected, setSelected] = useState<number[]>([])
  const [open, setOpen] = useState(id)
  const [action, setAction] = useState<Operation>()
  const [find, setFind] = useState('')
  const [replacement, setReplacement] = useState('')
  const [format, setFormat] = useState('jsonl')
  const [split, setSplit] = useState('')
  const [task, setTask] = useState('')
  const [editing, setEditing] = useState(false)
  const [info, setInfo] = useState(false)
  const [sourceList, setSourceList] = useState(false)
  const { run, busy, error } = useAction()
  const limit = 32
  const { data, loading, error: failure } = useQuery<DocumentList>('documents', { dataset: item.id, query, offset, limit, filters }, 0, query ? 250 : 0)
  const files = useQuery<{sources:string[],sources_truncated:boolean}>('documents', sourceList ?
    {dataset:item.id,limit:1,filters:{list_sources:true}} : null)
  const total = data?.total ?? 0
  const marked = Boolean(item.meta.review_required)
  const checked = data?.items.length ? data.items.every(doc => selected.includes(doc.id)) : false
  function filter(key: string, value: unknown) {
    const next = { ...filters }
    if (value) next[key] = value
    else delete next[key]
    setFilters(next)
    setOffset(0)
  }
  function choose(ids: number[], enabled: boolean) {
    const next = enabled ? [...new Set([...selected, ...ids])] : selected.filter(i => !ids.includes(i))
    if (next.length > 20000) return toast('Выберите до 20 000 документов за раз.','error')
    setSelected(next)
  }
  function save(options: Dict, exporting = false) {
    run(async () => {
      const suffix = exporting ? ' · экспорт' : ' · новая версия'
      const task = await submit(exporting ? 'export_dataset' : 'revise', item.name.slice(0,160 - suffix.length) + suffix, {
        dataset: item.id, options,
      })
      setTask(task.id)
      setAction(undefined)
      setOpen(0)
      setSelected([])
    })
  }
  function apply() {
    if (action === 'replace') save({ find, replace: replacement, ids: selected })
    else if (action === 'exclude') save({ exclude: selected })
    else if (action === 'approve') save({ approve: selected })
    else if (action === 'export') save({ format, ids: selected, ...(split && !selected.length ? { split } : {}) }, true)
  }
  const count = selected.length
  return <div className="stack">
    {marked && <Notice tone="warn">Синтетические примеры изолированы. Проверьте документы и одобрите выбранные для создания учебного набора.</Notice>}
    <div className="split">
      <div className="summary-values">
        <span>Документы <b>{num(item.meta.count)}</b></span><span>Обучение <b>{num(item.meta.train)}</b></span>
        <span>Проверка <b>{num(item.meta.val)}</b></span><span>Тест <b>{num(item.meta.test)}</b></span>
      </div>
      <div className="row">
        <Button variant="ghost" icon={ListFilter} onClick={() => setInfo(!info)} aria-expanded={info}>Состав и версии</Button>
        <Button variant="ghost" icon={Pencil} title="Изменить название и заметки" onClick={() => setEditing(true)}/>
        <Reveal path={item.path}/>
        <Button icon={Download} onClick={() => setAction('export')}>Экспорт</Button>
      </div>
    </div>
    {info && <Panel><Stats item={item}/></Panel>}
    <JobProgress id={task}/>
    <Panel className="doc-table">
      <div className="doc-filters">
        <input type="search" placeholder="Поиск по тексту" aria-label="Поиск по тексту" maxLength={1000} value={query} onChange={e => { setQuery(e.target.value); setOffset(0) }}/>
        <select value={filters.split || ''} onChange={e => filter('split', e.target.value)} aria-label="Выборка">
          <option value="">Все выборки</option>
          {Object.entries(splits).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
        </select>
        <select value={filters.kind || ''} onChange={e => filter('kind', e.target.value)} aria-label="Формат">
          <option value="">Все типы</option>
          {Object.entries(kinds).map(([id, label]) => <option key={id} value={id}>{label}</option>)}
        </select>
        <select value={filters.language || ''} onChange={e => filter('language', e.target.value)} aria-label="Язык">
          <option value="">Все языки</option><option value="ru">Русский</option><option value="en">Английский</option><option value="other">Другие</option>
        </select>
        <Toggle checked={Boolean(filters.flagged)} onChange={enabled => filter('flagged', enabled)}>С отметками</Toggle>
        <Button className="slim" aria-expanded={sourceList} onClick={() => { if (sourceList) filter('source',''); setSourceList(!sourceList) }}>
          {sourceList ? 'Убрать фильтр источника' : 'По источнику'}
        </Button>
      </div>
      {sourceList && <div className="source-choice">
        {files.loading ? <Loading/> : files.error ? <Notice tone="error">{files.error}</Notice> :
          <Field label="Источник" hint={files.data?.sources_truncated ? 'Показаны первые 300 источников.' : undefined}>
            <select value={filters.source || ''} onChange={e => filter('source',e.target.value)}>
              <option value="">Все файлы</option>
              {files.data?.sources?.map(path => <option key={path} value={path}>{path}</option>)}
            </select>
          </Field>}
      </div>}
      <div className="split doc-toolbar">
        <div className="row"><small>{count ? 'Выбрано ' + num(count) : 'Найдено ' + num(total)}</small>
          {count > 0 && <Button className="slim" variant="ghost" onClick={() => setSelected([])}>Снять выбор</Button>}</div>
        <div className="row">
          {marked && <Button className="slim" disabled={!count} icon={Check} variant="primary" onClick={() => setAction('approve')}>Одобрить выбранные</Button>}
          <Button variant="ghost" icon={Replace} className="slim" onClick={() => setAction('replace')}>Заменить текст</Button>
          <Button variant="ghost" icon={X} className="slim" disabled={!count} onClick={() => setAction('exclude')}>Исключить</Button>
        </div>
      </div>
      {loading ? <Loading/> : failure ? <Notice tone="error">{failure}</Notice> : !data?.items.length ? <Empty title="Совпадений нет">Измените условия поиска.</Empty> :
        <div className="table-wrap"><table>
          <thead><tr><th><input type="checkbox" aria-label="Выбрать страницу" checked={checked} onChange={e => choose(data.items.map(doc => doc.id), e.target.checked)}/></th>
            <th>Документ</th><th>Тип</th><th>Выборка</th><th className="num">Символы</th><th className="num">Слова</th></tr></thead>
          <tbody>{data.items.map(doc => <tr key={doc.id} className={selected.includes(doc.id) ? 'selected' : ''}>
            <td><input type="checkbox" aria-label={'Выбрать документ ' + doc.id} checked={selected.includes(doc.id)} onChange={e => choose([doc.id], e.target.checked)}/></td>
            <td><button className="document-cell" onClick={() => setOpen(doc.id)}>
              <span>{doc.text}</span><small className="truncate" title={doc.source}>{doc.id} · {doc.source.split(/[\\/]/).at(-1)}
                {doc.flags.length > 0 && <span className="warning"> · Проверьте</span>}</small>
            </button></td>
            <td>{kinds[doc.kind]}</td><td>{splits[doc.split]}</td>
            <td className="num">{num(doc.chars)}</td><td className="num">{num(doc.words)}</td>
          </tr>)}</tbody>
        </table></div>}
      {total > limit && <div className="split pager"><small>{num(offset+1)}–{num(Math.min(total, offset + limit))} из {num(total)}</small>
        <div className="row"><Button disabled={!offset} onClick={() => setOffset(offset - limit)}>Назад</Button>
          <Button disabled={offset + limit >= total} onClick={() => setOffset(offset + limit)}>Дальше</Button></div></div>}
    </Panel>
    {open > 0 && <DocumentModal dataset={item.id} id={open} onClose={() => setOpen(0)} onEdit={edit => save({ edits: [edit] })}
      approve={marked ? () => { choose([open], true); setOpen(0) } : undefined}/>}
    {editing && <EditDetails record={item} onClose={() => setEditing(false)}/>}
    {action && <Modal title={titles[action]} onClose={() => setAction(undefined)}
      actions={<><Button onClick={() => setAction(undefined)}>Отмена</Button><Button variant="primary" busy={busy} onClick={apply} disabled={action === 'replace' && !find}>
        {action === 'export' ? 'Экспортировать' : 'Создать версию'}
      </Button></>}>
      <div className="stack">
        <p>{count ? 'Выбрано документов · ' + num(count) : action === 'export' && split ?
          'Будет выгружена только указанная выборка.' : 'Будет обработан весь датасет независимо от фильтров.'} Исходная версия сохранится.</p>
        {action === 'replace' && <>
          <Field label="Найти"><input data-focus value={find} onChange={e => setFind(e.target.value)}/></Field>
          <Field label="Заменить на" hint="Регистр учитывается. Пустая строка убирает совпадение."><input value={replacement} onChange={e => setReplacement(e.target.value)}/></Field>
        </>}
        {action === 'approve' && <Notice>Только выбранные проверенные записи будут перенесены в учебный набор.</Notice>}
        {action === 'export' && <>
          <Field label="Формат"><select value={format} onChange={e => setFormat(e.target.value)}>
            <option value="jsonl">JSONL</option><option value="parquet">Parquet</option>
            {!item.meta.synthetic && <><option value="csv">CSV</option><option value="txt">TXT</option></>}
          </select></Field>
          {!count && <Field label="Ограничить выборкой"><select value={split} onChange={e => setSplit(e.target.value)}>
            <option value="">Все документы</option>{Object.entries(splits).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
          </select></Field>}
        </>}
        {error && <Notice tone="error">{error}</Notice>}
      </div>
    </Modal>}
  </div>
}

export default function Datasets() {
  const { state, go, target } = useStudio()
  const [dataset, doc] = target.split('/')
  const list = byKind(state.items, 'dataset')
  const [initial] = useState(dataset || list[0]?.id)
  const item = list.find(i => i.id === initial) || list[0]
  return <Page title="Датасеты" actions={<><Button onClick={() => go('search')}>Поиск данных</Button>
    <Button variant="primary" icon={FilePlus2} onClick={() => go('prepare')}>Добавить данные</Button></>}>
    <ModuleShelf kind="datasets"/>
    <h2>Тексты и диалоги</h2>
    {item ? <>
      <div className="split">
        <select className="dataset-select" aria-label="Выбрать датасет" value={item.id} onChange={e => go('datasets', e.target.value)}>
          {list.map(row => <option key={row.id} value={row.id}>{row.name + (row.meta.review_required ? ' · На проверке' : '')}</option>)}
        </select>
        {!item.meta.review_required && <div className="row">
          <Button icon={TextCursorInput} onClick={() => go('tokenizers', item.id)}>Токенизатор</Button>
          <Button icon={BookOpen} onClick={() => go('knowledge', item.id)}>База знаний</Button>
        </div>}
      </div>
      <Browser key={item.id} item={item} id={Number(doc) || 0}/>
    </> : <Panel><Empty title="Библиотека пуста" icon={Files} actions={<Button onClick={() => go('prepare')}>Подготовить первый набор</Button>}>
      Выберите свои документы или найдите открытый источник, затем проверьте и очистите текст.
    </Empty></Panel>}
  </Page>
}
