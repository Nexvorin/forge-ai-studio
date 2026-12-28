import { useState } from 'react'
import { ArrowRight, FileSearch, FolderOpen, ListChecks, Search as SearchIcon } from 'lucide-react'
import { api, num, useAction, useStudio, type Dict } from '../studio'
import { Button, Empty, Field, Notice, NumberField, Page, Panel, Toggle } from '../ui'
import CatalogSource, { catalogSize, dataTypes, inferredTypes, providers, when, type Source } from '../CatalogSource'
import '../search.css'

type SearchResult = { items:Source[],terms:string[],warnings:string[] }
const MiB = 2 ** 20
const filters: [string,string,number][] = [
  ['min_bytes','От, МиБ',MiB], ['max_bytes','До, МиБ',MiB], ['min_examples','Минимум примеров',1],
  ['min_nonempty','Непустые, от %',.01], ['max_duplicates','Дубликаты, до %',.01],
]

function SearchOptions({ provider,value,set }: { provider:string,value:Dict,set:(v:Dict)=>void }) {
  const setKey = (key:string,n:string|number|boolean) => {
    const copy = { ...value, [key]:n }
    if (n === '') delete copy[key]
    set(copy)
  }
  return <details className="fold">
    <summary>Размер, формат, условия и качество</summary>
    <div className="stack">
      <div className="grid3">
        {provider === 'hf' && <Field label="Тип данных" hint="Оценка по названию, полям и меткам карточки.">
          <select value={value.data_type || ''} onChange={e => setKey('data_type',e.target.value)}>
            <option value="">Любой</option>
            {Object.entries(dataTypes).map(([id,label]) => <option key={id} value={id}>{label}</option>)}
          </select>
        </Field>}
        <Field label="Расширение"><input value={value.format || ''} placeholder="parquet" onChange={e => setKey('format',e.target.value)}/></Field>
        <Field label="Лицензия"><input value={value.license || ''} placeholder="CC BY" onChange={e => setKey('license',e.target.value)}/></Field>
        <Field label="Обновлено с"><input type="date" value={value.updated_from || ''} onChange={e => setKey('updated_from',e.target.value)}/></Field>
        {filters.filter(([key]) => provider === 'hf' || !['min_nonempty','max_duplicates','min_examples'].includes(key)).map(([key,label,unit]) =>
          <Field key={key} label={label}><input type="number" min={0} max={unit < 1 ? 100 : 1e12} step={unit === 1 ? 1 : 'any'}
            value={value[key] ?? ''} placeholder="Без ограничения" onChange={e => setKey(key,e.target.value)}/></Field>)}
      </div>
      <Toggle checked={Boolean(value.streaming)} onChange={v => setKey('streaming',v)}>Только форматы с потоковым чтением</Toggle>
      <small>Если критерий задан, результаты с неизвестным значением будут исключены.
        {provider === 'hf' && ' Фильтры долей используют доступную выборку только первых трёх результатов и могут замедлить поиск.'}</small>
    </div>
  </details>
}

export default function Search() {
  const { state,go } = useStudio()
  const [provider,setProvider] = useState('hf')
  const [query,setQuery] = useState('')
  const [language,setLanguage] = useState('')
  const [limit,setLimit] = useState(12)
  const [intelligent,setIntelligent] = useState(false)
  const [options,setOptions] = useState<Dict>({})
  const [result,setResult] = useState<SearchResult>()
  const [selected,setSelected] = useState<Source>()
  const { run,busy,error } = useAction()
  const url = provider === 'url'
  const dumps = provider === 'dumps'
  const canAssist = ['hf','models','github'].includes(provider)
  const available = Boolean(state.settings.local_model) && !state.hardware.gpu_blocked
  const search = () => run(async () => {
    setResult(undefined)
    const params:Dict = { provider,limit,language,...options }
    for (const [key,,unit] of filters) if (key in params) params[key] = Number(params[key])*unit
    if (canAssist && available && intelligent) params.intelligent = true
    const found = await api<SearchResult>('search',{ query:dumps ? 'Wikimedia' : query.trim(),options:params })
    setResult(found)
  })
  const downloads = state.jobs.filter(job => job.kind === 'download')
  return <Page title="Поиск данных" actions={<>
    <Button icon={ListChecks} onClick={() => go('queue','downloads')}>Загрузки{downloads.length ? ' · ' + downloads.length : ''}</Button>
    <Button icon={FolderOpen} onClick={() => go('prepare')}>Файлы на компьютере</Button>
  </>}>
    {selected ? <CatalogSource source={selected} back={() => setSelected(undefined)}/> : <>
      <Panel>
        <form className="stack" onSubmit={e => { e.preventDefault(); search() }}>
          <div className="search-grid">
            <Field label="Источник"><select value={provider} disabled={busy} onChange={e => {
              const next = e.target.value
              if (next === 'url' || url) setQuery('')
              setProvider(next)
              setOptions({})
              setResult(undefined)
              setIntelligent(false)
            }}>
              {Object.entries(providers).map(([key,label]) => <option key={key} value={key}>{label}</option>)}
            </select></Field>
            {!dumps && <Field label={url ? 'Открытая ссылка HTTPS' : 'Тема или задача'}>
              <input type={url ? 'url' : 'search'} value={query} maxLength={url ? 2048 : 300} required
                placeholder={url ? 'https://…' : provider === 'models' ? 'Название модели или автор' : 'Например, русскоязычные диалоги для обучения'}
                onChange={e => setQuery(e.target.value)}/>
            </Field>}
            <Button variant="primary" icon={SearchIcon} type="submit" busy={busy} disabled={!dumps && !query.trim()}>{dumps ? 'Найти выпуски' : url ? 'Проверить ссылку' : 'Найти'}</Button>
          </div>
          {!url && <>
            <div className="search-tools">
              <Field label="Язык"><input value={language} maxLength={12} list="language-list" placeholder="Авто" onChange={e => setLanguage(e.target.value)}/></Field>
              <datalist id="language-list"><option value="ru">Русский</option><option value="en">Английский</option><option value="de">Немецкий</option>
                <option value="fr">Французский</option><option value="es">Испанский</option><option value="zh">Китайский</option></datalist>
              {!dumps && <NumberField label="Результатов" value={limit} min={1} max={40} onChange={setLimit}/>}
              {canAssist && <div className="stack tight">
                <Toggle checked={available && intelligent} disabled={!available} onChange={setIntelligent}>Уточнить запрос локальной моделью</Toggle>
                {!state.settings.local_model ? <button type="button" className="small text-link" onClick={() => go('settings')}>Подключить модель в настройках</button> :
                  <small>{state.hardware.gpu_blocked || state.settings.local_model}</small>}
              </div>}
            </div>
            {!dumps && <SearchOptions provider={provider} value={options} set={setOptions}/>}
          </>}
          <small>{url ? 'Только публичные адреса без паролей, ключей и приватных параметров.' :
            'Поставщик получит поисковые слова и фильтры. Файлы с компьютера не отправляются. Для личных документов выберите локальную обработку.'}</small>
        </form>
      </Panel>
      {error && <Notice tone="error">{error}</Notice>}
      {result ? <>
        <div className="split"><h2>Источники · {num(result.items.length)}</h2>{!!result.terms.length && <small>Слова для поиска · {result.terms.join(', ')}</small>}</div>
        {result.warnings.map((warning,i) => <Notice key={i} tone="warn">{warning}</Notice>)}
        {result.items.length ? <div className="table-wrap source-results">
          <table><thead><tr><th>Источник</th><th>Объём</th><th>Лицензия</th><th>Обновлён</th><th>Материалы</th></tr></thead>
            <tbody>{result.items.map((row,i) => <tr key={row.id + '-' + i}>
              <td><div className="stack tight">
                <button type="button" className="text-link" onClick={() => setSelected(row)}>{row.name}</button>
                {row.description && <small className="source-description">{row.description}</small>}
                <small>{[row.language,inferredTypes(row),row.formats?.join(', '),row.examples != null && num(row.examples) + ' примеров'].filter(Boolean).join(' · ')}</small>
              </div></td><td>{catalogSize(row)}</td><td>{row.license || 'Не указана'}</td><td>{when(row.updated)}</td>
              <td><Button variant="ghost" onClick={() => setSelected(row)}>Подробнее<ArrowRight/></Button></td>
            </tr>)}</tbody>
          </table>
        </div> : <Empty icon={FileSearch} title="Подходящих источников не найдено">Уточните тему или уберите часть критериев. У некоторых каталогов неполные описания.</Empty>}
      </> : !busy && !error && <div className="search-facts">
        <h2>Где искать</h2>
        <div><strong>Готовые корпуса и модели</strong><span>Репозитории Hugging Face, документация об обучении и примеры наборов, если они открыты.</span></div>
        <div><strong>Книги и статьи</strong><span>Страницы Википедии и Викиучебника, выгрузки Wikimedia с проверкой частей.</span></div>
        <div><strong>Код и документация</strong><span>Публичные репозитории GitHub и прямые ссылки на разрешённые материалы.</span></div>
        <small>Перед загрузкой изучите описание и лицензию. Файлы выбираются отдельно в карточке источника.</small>
      </div>}
    </>}
  </Page>
}
