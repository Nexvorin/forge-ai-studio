import { useState } from 'react'
import { Archive, ArrowRight, ChevronLeft, ChevronRight, Download, HardDrive, RotateCcw } from 'lucide-react'
import { bytes, dateTime, num, shortNum, useAction, useQuery, useStudio, type Dict, type Item, type Schedule } from './studio'
import { Button, CopyButton, Empty, Field, JobProgress, Loading, Notice, NumberField, Panel, Readings, Toggle } from './ui'
import { ScheduleFields } from './runs'

const MiB = 2 ** 20
const digest = /^[a-fA-F0-9]{64}$/
type SourceFile = { path:string, bytes:number|null, sha256:string|null, url:string }
export type Source = Dict & { provider:string, name:string, id:string, url:string }
type Details = Source & { files:SourceFile[], samples:string[], warnings:string[] }
export const providers: Record<string,string> = {
  hf:'Hugging Face · датасеты', models:'Hugging Face · модели', github:'GitHub',
  wikipedia:'Википедия', wikibooks:'Викиучебник', dumps:'Выгрузки Wikimedia', url:'Прямая ссылка HTTPS',
}
export const dataTypes: Record<string,string> = {
  text:'Тексты', dialogue:'Диалоги', qa:'Вопросы и ответы', code:'Код', preference:'Пары предпочтений',
}
export const inferredTypes = (item:Source) => item.data_types?.map((key:string) => dataTypes[key] || key).join(', ')
export const catalogSize = (item:Source) => item.bytes != null ? bytes(item.bytes) : 'Не указан'
export const when = (value?: string) => value && !Number.isNaN(Date.parse(value)) ? dateTime(value) : value || 'Нет данных'

export default function CatalogSource({ source,back }: { source:Source,back:()=>void }) {
  const { data,loading,error,reload } = useQuery<Details>('source_info',{ source })
  return <div className="stack">
    <div className="split">
      <Button icon={ChevronLeft} onClick={back}>Результаты поиска</Button>
      <small>{providers[source.provider]}</small>
    </div>
    {loading && <Loading text="Читаем описание, состав и доступные образцы"/>}
    {error && <Notice tone="error">{error} <Button icon={RotateCcw} onClick={reload}>Повторить</Button></Notice>}
    {data && <DetailsView info={data}/>}
  </div>
}

function Origin({ info }: { info:Details }) {
  const stats = info.sample_stats
  const estimate = info.token_estimate
  return <Panel title={info.name} actions={<CopyButton label="Скопировать адрес" text={info.url}/>}>
    <div className="stack">
      <small className="mono">{info.url}</small>
      {info.description && <p className="secondary">{info.description}</p>}
      <div className="grid2">
        <Readings rows={[
          ['Данные',providers[info.provider]], ['Язык',info.language || info.code_language],
          ['Дата изменения',when(info.updated)], ['Лицензия',info.license || 'Не указана'],
        ]}/>
        <Readings rows={[
          ['Форматы',info.formats?.join(', ') || 'Не указаны'], ['Объём файлов',catalogSize(info)],
          ['Примеры',num(info.examples)], ['Потоковое чтение',info.streaming == null ? 'Нет данных' : info.streaming ? 'По формату' : 'Нет'],
        ]}/>
      </div>
      {inferredTypes(info) && <small>Предполагаемый тип по названию, полям и меткам · {inferredTypes(info)}</small>}
      {info.license_url && <div className="row"><small className="grow">{info.license_url}</small><CopyButton label="Адрес лицензии" text={info.license_url}/></div>}
      {info.revision && <small className="mono">Ревизия · {info.revision}</small>}
      {!!info.warnings?.length && info.warnings.map((message,i) => <Notice key={i} tone="warn">{message}</Notice>)}
      {info.samples.length > 0 ? <div className="stack">
        <h3>До загрузки</h3>
        {stats && <>
          <p className="secondary">{stats.method}</p>
          <small>Проверено {num(stats.n)} · пустых {num(stats.empty)} · точных повторов {num(stats.repeated)}. Выводы относятся только к выборке.</small>
        </>}
        {estimate && <p>Оценка токенов · {shortNum(estimate.low)} — {shortNum(estimate.high)}. <span className="muted">{estimate.method}</span></p>}
        {info.samples.map((text,i) => <details key={i} className="fold" open={i === 0}>
          <summary>Образец {i + 1}</summary><div className="sample-preview">{text}</div>
        </details>)}
      </div> : info.provider !== 'models' && <small>Поставщик не предоставил образцов для оценки качества.</small>}
    </div>
  </Panel>
}

function DetailsView({ info }: { info:Details }) {
  const { state,submit,go } = useStudio()
  const { run,busy,error } = useAction()
  const [selected,setFiles] = useState<string[]>([])
  const [hashes,setHashes] = useState<Record<string,string>>({})
  const [page,setPage] = useState(0)
  const [filter,setFilter] = useState('')
  const [confirmed,setConfirmed] = useState(false)
  const [limit,setLimit] = useState(256)
  const [rate,setRate] = useState(0)
  const [parallel,setParallel] = useState(1)
  const [schedule,setSchedule] = useState<Schedule>({})
  const [id,setId] = useState('')
  const [name,setName] = useState(info.name.slice(0,160))
  const files = info.files.filter(file => file.path.toLowerCase().includes(filter.toLowerCase()))
  const picked = new Set(selected)
  const known = info.files.filter(f => picked.has(f.path))
  const manual = known.filter(file => file.sha256 == null)
  const missing = manual.filter(file => !digest.test(hashes[file.path] || ''))
  const invalid = known.some(file => file.sha256 != null && !digest.test(file.sha256))
  const size = known.reduce((total,f) => total + (f.bytes || 0),0)
  const unknown = known.filter(f => f.bytes == null).length
  const estimated = Math.floor(limit * MiB)
  const incompatible = info.gated || info.private
  const free = state.hardware.disks.find(disk => state.root.toLowerCase().startsWith(disk.path.toLowerCase()))?.free
  const low = free != null && estimated + (state.settings.disk_gb || 0) * 2 ** 30 > free
  const over = size > estimated || known.length > 2048
  const model = info.provider === 'models'
  const blocked = !name.trim() || !known.length || missing.length > 0 || invalid || !confirmed || incompatible || low || over || Boolean(id)
  const prior = state.items.filter(row => row.kind === 'download' && row.meta.source?.url === info.url)
  const step = 32
  const pages = Math.ceil(files.length / step)
  const current = files.slice(page * step, (page + 1) * step)
  const change = (next:string[]) => { setFiles(next); setConfirmed(false) }
  const start = () => run(async () => {
    const task = await submit('download',name,{ source:info,options:{
      files:selected, license_confirmed:confirmed,max_bytes:estimated,rate_kbps:rate,parallel,
      checksums:Object.fromEntries(manual.map(file => [file.path,hashes[file.path]])),
    } },schedule)
    setId(task.id)
  })
  function result(item:Item) {
    return <Button onClick={() => go(model ? 'models' : 'prepare',item.id)}>
      {model ? 'Импортировать модель' : 'Подготовить данные'}<ArrowRight/>
    </Button>
  }
  return <div className="columns">
    <div className="stack">
      <Origin info={info}/>
      <Panel title={'Файлы · ' + num(info.files.length)}>
        <div className="stack">
          {model && <small>Для импорта модели нужны сама архитектура, полный набор весов и словарь. Проверьте формат и поддерживаемое семейство в описании поставщика.</small>}
          {info.files.length > 6 && <input type="search" aria-label="Фильтр файлов" placeholder="Фильтр по имени файла" value={filter} onChange={e => { setFilter(e.target.value); setPage(0) }}/>}
          {files.length ? <>
            <div className="split">
              <button type="button" className="text-link" disabled={!!id} onClick={() => change([...new Set([...selected,...current.map(f => f.path)])])}>Выбрать на странице</button>
              <button type="button" className="text-link" disabled={!selected.length || !!id} onClick={() => change([])}>Снять выбор</button>
            </div>
            <div className="file-list">{current.map(file => <div key={file.path}>
              <label>
                <input type="checkbox" checked={picked.has(file.path)} disabled={!!id}
                  onChange={e => change(e.target.checked ? [...selected,file.path] : selected.filter(key => key !== file.path))}/>
                <span>{file.path}<small>{file.sha256 ? 'SHA-256 поставщика · ' + file.sha256 : 'Поставщик не указал SHA-256'}</small></span>
                <span className="mono">{bytes(file.bytes)}</span>
              </label>
              {picked.has(file.path) && file.sha256 == null && <div className="file-hash">
                <input type="text" className="mono" aria-label={'SHA-256 · ' + file.path} placeholder="SHA-256 · 64 знака"
                  name={'digest-'+info.files.indexOf(file)} spellCheck={false} autoComplete="off" disabled={!!id} value={hashes[file.path] || ''}
                  aria-invalid={Boolean(hashes[file.path]) && !digest.test(hashes[file.path])}
                  onChange={e => { setHashes({...hashes,[file.path]:e.target.value.trim()}); setConfirmed(false) }}/>
              </div>}
            </div>)}</div>
            {pages > 1 && <div className="row">
              <Button title="Предыдущая страница" icon={ChevronLeft} disabled={!page} onClick={() => setPage(page-1)}/>
              <small>{page+1} / {pages}</small>
              <Button title="Следующая страница" icon={ChevronRight} disabled={page+1 >= pages} onClick={() => setPage(page+1)}/>
            </div>}
          </> : <Empty title="Нет доступных файлов">Проверьте фильтр, ограничения поставщика и поддерживаемые форматы.</Empty>}
        </div>
      </Panel>
    </div>
    <Panel title="Параметры загрузки" className="download-config">
      <form className="stack" onSubmit={e => { e.preventDefault(); if (!blocked) start() }}>
        <Field label="Название загрузки"><input maxLength={160} value={name} required onChange={e => setName(e.target.value)}/></Field>
        <Readings rows={[
          ['Файлов выбрано',num(known.length)], ['Объём',(unknown ? 'От ' : '') + bytes(size)],
          ['Свободно',bytes(free)], ['Резерв',bytes((state.settings.disk_gb || 0)*2**30)],
        ]}/>
        <div className="stack tight">
          <small className="mono">{state.root}\downloads</small>
          <button type="button" className="text-link" onClick={() => go('storage')}><HardDrive/> Управление хранилищем</button>
        </div>
        <NumberField label="Предел загрузки, МиБ" hint="Студия остановит загрузку при достижении предела." min={1} max={104857600} value={limit} onChange={setLimit}/>
        {size > estimated && <Button onClick={() => setLimit(Math.ceil(size / MiB))}>Задать {num(Math.ceil(size/MiB))} МиБ</Button>}
        {!!unknown && <Notice tone="warn">Для {num(unknown)} файлов размер неизвестен. Укажите допустимый предел.</Notice>}
        {invalid && <Notice tone="error">У поставщика неверный формат SHA-256. Снимите выбор с этого файла.</Notice>}
        {missing.length > 0 && <Notice tone="warn">
          Введите для каждого отмеченного файла без контрольной суммы SHA-256 из доверенного источника. До сверки файл не появится в библиотеке.
          <button type="button" className="text-link" onClick={()=>{
            setFilter('')
            setPage(Math.floor(info.files.indexOf(missing[0])/step))
            requestAnimationFrame(()=>document.getElementsByName('digest-'+info.files.indexOf(missing[0]))[0]?.focus())
          }}>Заполнить · {num(missing.length)}</button>
        </Notice>}
        {over && <Notice tone="warn">{known.length > 2048 ? 'За одну загрузку можно выбрать до 2 048 файлов.' : 'Объём выбранных файлов превышает предел.'}</Notice>}
        {low && <Notice tone="warn">Для указанного предела и резерва недостаточно места.</Notice>}
        {prior.length > 0 && <Notice>Ранее загружено из этого источника · {num(prior.length)}. <button type="button" className="text-link" onClick={() => go(model ? 'models' : 'prepare',prior[0].id)}>Открыть последнюю загрузку</button></Notice>}
        <details><summary>Скорость и расписание</summary>
          <div className="stack">
            <NumberField label="Скорость, КиБ/с" hint="0 без ограничения" min={0} max={1000000} value={rate} onChange={setRate}/>
            <NumberField label="Соединения" min={1} max={3} value={parallel} onChange={setParallel}
              disabled={['dumps','wikipedia','wikibooks'].includes(info.provider)} hint="Wikimedia всегда использует одно соединение."/>
            <ScheduleFields value={schedule} set={setSchedule}/>
          </div>
        </details>
        {incompatible ? <Notice tone="warn">Доступ ограничен владельцем. Загрузка недоступна.</Notice> : <>
          <small>{info.license ? 'Лицензия · ' + info.license : 'Лицензия не указана. Проверьте условия использования у поставщика.'}</small>
          <Toggle checked={confirmed} onChange={setConfirmed} disabled={!known.length || !!id}>Я проверил условия и имею право загрузить и использовать выбранные файлы</Toggle>
          <Button variant="primary" icon={Download} busy={busy} disabled={blocked} type="submit">Добавить в очередь</Button>
        </>}
        {error && <Notice tone="error">{error}</Notice>}
        <JobProgress id={id} action={result}/>
        {id && <Button icon={Archive} onClick={() => go('queue',id)}>Открыть задачу</Button>}
      </form>
    </Panel>
  </div>
}
