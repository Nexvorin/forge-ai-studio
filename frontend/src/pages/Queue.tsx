import { useState } from 'react'
import { ArrowRight, Clock, ListChecks, Pause, Play, Search } from 'lucide-react'
import { active, api, bytes, dateTime, deviceName, duration, itemRoute, kindText, num, setupTarget, statusText, useAction, useStudio, type Job } from '../studio'
import { Button, Empty, Meter, Notice, Page, Panel, Readings, Reveal, Status, TabBar } from '../ui'
import { ChainButton, Pipelines } from '../Pipeline'
import { JobControls, ScheduleButton } from '../runs'
import '../records.css'
import { useRecordMenu } from '../RecordMenu'

function Task({ job }: { job: Job }) {
  const { state, go } = useStudio()
  const result = state.items.find(i => i.id === job.result.item_id || i.meta.job_id === job.id)
  const final = job.status === 'completed'
  const download = job.kind === 'download'
  const m = job.latest || {}
  const name = (id: string) => state.jobs.find(j => j.id === id)?.name || id
  return <Panel title={job.name} className="task-summary" actions={<Status value={job.status}/>}>
    <div className="stack">
      <div className="split secondary"><span>{job.stage || kindText[job.kind]}</span><strong>{job.progress != null && num(job.progress * 100, 1) + ' %'}</strong></div>
      <Meter value={job.progress} label={job.name}/>
      {job.error && <Notice tone="error">{job.error}</Notice>}
      <div className="row">
        <JobControls job={job}/>
        {job.status === 'queued' && <ScheduleButton job={job}/>}
      </div>
      <Readings rows={[
        ['Операция', kindText[job.kind] || job.kind],
        ['Устройство', deviceName(job.device)],
        ['Создано', dateTime(job.created)],
        ['Приоритет', num(job.priority)],
        ['Запуск', job.started ? dateTime(job.started) : job.run_at ? dateTime(job.run_at) : 'По очереди'],
        ...(job.ended ? [['Завершение', dateTime(job.ended)] as [string, string]] : []),
        ...(m.done != null && active(job) ? [['Обработано', (download ? bytes(m.done) : num(m.done)) + (m.total ? ' / ' + (download ? bytes(m.total) : num(m.total)) : '')] as [string, string]] : []),
        ...(download && active(job) ? [['Скорость', m.bytes_per_sec == null ? 'Нет данных' : bytes(m.bytes_per_sec) + '/с'], ['До конца', duration(m.eta)]] as [string, string][] : []),
        ...(job.after.length ? [['Зависит от', job.after.map(name).join(', ')] as [string,string]] : []),
      ]}/>
      {final && job.kind === 'benchmark' && <Readings className="ruled" rows={[
        ['Токенов в секунду', num(job.result.tps)], ['Шагов в секунду', num(job.result.steps_per_second, 2)],
        ['Пиковая VRAM', bytes(job.result.peak_vram_bytes)], ['Пакет', num(job.result.batch_size)],
      ]}/>}
      {download && <div className="stack tight">
        <h3>Материалы</h3>
        <small>{job.params.source?.name} · {job.params.source?.license || 'Лицензия не указана'}</small>
        <small className="mono">{job.params.source?.url}</small>
        {final && <p>На диске {bytes(job.result.bytes)}</p>}
        <details><summary>Файлы и проверка целостности</summary>
          <div className="table-wrap"><table><thead><tr><th>Путь</th><th>Объём</th><th>SHA-256</th></tr></thead>
            <tbody>{(job.result.files || job.params.source?.files || []).map((file:{path:string,bytes:number,sha256?:string,verified?:boolean}) =>
              <tr key={file.path}><td>{file.path}</td><td>{bytes(file.bytes)}</td><td>
                {file.verified ? 'Совпадает с контрольной суммой поставщика' : final ? 'Локальная сумма' : 'По данным поставщика'}
                <div className="mono small">{file.sha256 || 'Не указана'}</div>
              </td></tr>)}</tbody></table></div>
        </details>
      </div>}
      <div className="row">
        {job.kind.startsWith('vision_') && <Button onClick={() => go('vision',job.id)}>Распознавание<ArrowRight/></Button>}
        {job.kind.startsWith('imaging_') && <Button onClick={() => go('imaging',job.id)}>Генерация изображений<ArrowRight/></Button>}
        {job.kind === 'train' && <Button onClick={() => go('train', job.id)}>К обучению<ArrowRight/></Button>}
        {job.guided && <Button onClick={()=>go('language','guided/'+job.guided)}>Открыть пошаговый проект</Button>}
        <ChainButton job={job}/>
        {job.kind === 'generate' && job.params.chat && <Button onClick={() => go('chat', job.params.chat)}>К диалогу<ArrowRight/></Button>}
        {(['arena','evaluate','diagnose','compare_logits'].includes(job.kind) || job.kind === 'generate' && !job.params.chat) && <Button onClick={() => go('test', job.id)}>К проверке<ArrowRight/></Button>}
        {job.kind.startsWith('distill_') && <Button onClick={() => go('distill',job.params.study)}>К дистилляции<ArrowRight/></Button>}
        {job.kind === 'benchmark' && <Button onClick={() => go(...setupTarget(job))}>К настройке обучения<ArrowRight/></Button>}
        {result && <><Button onClick={() => go(result.meta.source?.provider === 'models' ? 'models' : itemRoute[result.kind], result.id)}>{result.kind === 'download' ?
          result.meta.source?.provider === 'models' ? 'Импортировать модель' : 'Подготовить данные' : result.kind === 'export' ? 'В хранилище' : 'Открыть результат'}<ArrowRight/></Button><Reveal path={result.path}/></>}
      </div>
    </div>
  </Panel>
}

export default function Queue() {
  const { state, refresh, target, go } = useStudio()
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState('')
  const [selection,setSelection] = useState(target)
  const [downloads,setDownloads] = useState(target === 'downloads')
  const {menu,show} = useRecordMenu()
  const { busy, run } = useAction()
  const filtered = state.jobs.filter(j => (!downloads || j.kind === 'download') && (!status || j.status === status) && (j.name + ' ' + kindText[j.kind]).toLowerCase().includes(query.toLowerCase()))
    .sort((a,b) => Number(active(b)) - Number(active(a)) || Number(b.status === 'running') - Number(a.status === 'running') ||
      (a.status === 'queued' && b.status === 'queued' ? b.priority - a.priority || a.created - b.created : b.updated - a.updated))
  const selected = filtered.find(job => job.id === selection) || filtered[0]
  const paused = state.queue_paused
  const chains = target === 'chains' || target.startsWith('chain/')
  return <Page title="Очередь задач" subtitle="Более высокий приоритет ускоряет запуск среди готовых задач."
    actions={<><ChainButton/><Button icon={paused ? Play : Pause} variant={paused ? 'primary' : 'default'} busy={busy} onClick={() => run(async () => {
      await api('queue', { paused: !paused })
      await refresh()
    })}>{paused ? 'Продолжить очередь' : 'Приостановить очередь'}</Button></>}>
    {paused && <Notice tone="warn">Запущенные процессы работают. Новые задачи ждут продолжения очереди.</Notice>}
    <TabBar label="Вид очереди" tabs={[['jobs','Задачи'],['chains','Цепочки']]} value={chains ? 'chains' : 'jobs'}
      onChange={next => go('queue',next === 'chains' ? 'chains' : '')}/>
    {chains ? <Pipelines selected={target.split('/')[1] || ''}/> : state.jobs.length === 0 ? <Panel><Empty title="В студии пока нет задач" icon={ListChecks} actions={<Button onClick={() => go('prepare')}>Добавить данные</Button>}>
      Подготовка, обучение и генерация выполняются отдельно от окна. Здесь можно следить за ходом каждой операции.
    </Empty></Panel> : <div className="records">
      <section>
        <div className="record-tools">
          <input type="search" aria-label="Поиск задач" placeholder="Поиск задач" value={query} onChange={e => setQuery(e.target.value)}/>
          <select className="short-select" value={status} aria-label="Статус" onChange={e => setStatus(e.target.value)}>
            <option value="">Все статусы</option>
            {Object.entries(statusText).filter(([key]) => key !== 'unknown').map(([key, value]) => <option key={key} value={key}>{value}</option>)}
          </select>
        </div>
        <Button className="slim" variant="ghost" aria-pressed={downloads} onClick={() => setDownloads(!downloads)}>Только загрузки</Button>
        <div className="record-list">
          {filtered.map(j => <button className="record-entry" key={j.id} aria-pressed={j.id === selected?.id} aria-haspopup="menu"
            data-learn={j.kind==='export_model'&&j.status==='completed'?'completed-export':undefined} data-job={j.id}
            onContextMenu={e => show(e,j)} onClick={() => setSelection(j.id)}>
            <span className="split"><strong>{j.name}</strong><Status value={j.status}/></span>
            <span className="split small muted"><span>{kindText[j.kind] || j.kind}</span>
              {j.run_at && j.status === 'queued' ? <span className="row"><Clock/>{dateTime(j.run_at)}</span> : dateTime(j.updated)}
            </span>
            {active(j) && <Meter value={j.progress} label={j.name}/>}
          </button>)}
          {!filtered.length && <Empty icon={Search} title="Нет подходящих задач">Измените фильтры</Empty>}
        </div>
      </section>
      {selected && <Task job={selected} key={selected.id}/>}
      {menu}
    </div>}
  </Page>
}
