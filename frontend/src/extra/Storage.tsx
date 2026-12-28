import { useEffect, useState } from 'react'
import { ArrowLeft, ArrowRight, ArchiveRestore, FolderSymlink, LockKeyhole, RefreshCw, Trash2, Undo2, X } from 'lucide-react'
import { api, bytes, dateTime, num, useAction, useQuery, useStudio, type Dict } from '../studio'
import { Button, CopyButton, Empty, Field, Loading, Meter, Modal, Notice, Page, Panel, PathInput, Readings, Reveal, Toggle } from '../ui'
import './storage.css'

function Move({close,start,importing}:{close:()=>void,start:()=>void,importing:boolean}){
  const {state}=useStudio()
  const [source,select]=useState(importing?'':state.root)
  const [destination,path]=useState(importing?state.root+'-Reforge':'')
  const [plan,inspect]=useState<Dict>()
  const [activate,choose]=useState(true)
  const [accepted,agree]=useState(false)
  const {run,busy,error}=useAction()
  const busyJobs=state.jobs.some(j=>j.status==='running')
  return <Modal title={importing?'Импорт библиотеки Forge 0.2 / 0.3':'Копирование библиотеки'} onClose={close} actions={<>
    <Button onClick={close} disabled={busy}>Отмена</Button>
    {plan?.possible?<Button variant="primary" disabled={busyJobs||!accepted} busy={busy} onClick={()=>run(async()=>{
      await api(importing?'storage_import':'storage_move',{source:plan.source,destination:plan.destination,digest:plan.digest,activate,confirmed:true})
      start()
    })}>{activate?'Скопировать и открыть':'Сохранить копию'}</Button>:
      <Button variant="primary" disabled={!destination.trim()||!source.trim()} busy={busy} onClick={()=>run(async()=>{
        inspect(await api(importing?'storage_preview_import':'storage_preview_move',{source,destination}))
      })}>Проверить место и связи</Button>}
  </>}>
    <div className="stack">
      {importing ? <>
        <p>Закройте прежнюю студию и выберите свою папку ForgeStudio с файлом studio.sqlite3. Откроется отдельная копия. Библиотеки останутся независимыми.</p>
        <PathInput label="Папка прежней библиотеки" kind="folder" value={source}
          onChange={v=>{select(v);inspect(undefined);agree(false)}}/>
      </> : <div><h3>Источник</h3><code className="small">{state.root}</code></div>}
      <PathInput label="Новая папка библиотеки" kind="folder" value={destination} placeholder="Полный путь к новой папке"
        onChange={v=>{path(v);inspect(undefined);agree(false)}}/>
      <p className="secondary">Выберите существующий каталог и допишите имя новой папки. Приостановите работающие задачи и активные цепочки. Внешние файлы останутся на своих местах.</p>
      <Toggle checked={activate} onChange={v=>{choose(v);agree(false)}}>После проверки открыть копию и использовать её при следующем запуске</Toggle>
      {plan && <>
        <Readings rows={[[ 'Файлы',num(plan.count)],['Объём',bytes(plan.bytes)],['Свободно на новом диске',bytes(plan.free)]]}/>
        {importing && <><Readings rows={[[ 'Объекты',num(plan.objects)],['Запуски',num(plan.jobs)],['Будут на паузе',num(plan.queued)]]}/>
          <Notice>Ожидающие задачи можно будет запустить вручную. Исходная папка останется без изменений.</Notice></>}
        {plan.warnings.map((w:string)=><Notice tone="warn" key={w}>{w}</Notice>)}
        {plan.blocked.map((w:string)=><Notice tone="error" key={w}>{w}</Notice>)}
        {plan.possible&&<Toggle checked={accepted} onChange={agree}>Путь проверен. Исходная библиотека сохранится, изменения в копиях не синхронизируются.</Toggle>}
      </>}
      {busyJobs&&<Notice tone="warn">Дождитесь остановки активных задач.</Notice>}
      {error&&<Notice tone="error">{error}</Notice>}
    </div>
  </Modal>
}

function Removal({plan,close,done}:{plan:Dict,close:()=>void,done:(v:Dict)=>void}){
  const {run,busy,error}=useAction()
  const [accepted,agree]=useState(false)
  return <Modal title="Проверка перед удалением" onClose={close} actions={<>
    <Button onClick={close} disabled={busy}>Отмена</Button>
    <Button icon={Trash2} variant="danger" disabled={!accepted||!plan.possible} busy={busy} onClick={()=>run(async()=>{
      done(await api('storage_cleanup',{keys:plan.keys,digest:plan.digest,confirmed:true}))
    })}>Удалить · {bytes(plan.bytes)}</Button>
  </>}>
    <div className="stack">
      {plan.blocked.map((s:string)=><Notice tone="error" key={s}>{s}</Notice>)}
      <div className="stack tight">{plan.consequences.map((s:string,i:number)=><p key={i}>{s}</p>)}</div>
      <h3>Файлов · {num(plan.count)}</h3>
      <div className="storage-files">{plan.files.map((f:Dict)=><div key={f.path}>
        <code className="small">{f.path}</code><span>{bytes(f.bytes)}</span></div>)}</div>
      {plan.possible&&<Toggle checked={accepted} onChange={agree}>Список проверен. Удалить эти файлы без возможности отмены.</Toggle>}
      {error&&<Notice tone="error">{error}</Notice>}
    </div>
  </Modal>
}

export default function Storage(){
  const {state,refresh,toast}=useStudio()
  const {run,busy,error}=useAction()
  const [filter,select]=useState('')
  const [free,onlyFree]=useState(false)
  const [query,find]=useState('')
  const [selected,pick]=useState('')
  const [index,at]=useState(0)
  const [checked,check]=useState<string[]>([])
  const [move,copy]=useState<''|'copy'|'import'|'return'>('')
  const [plan,preview]=useState<Dict>()
  const [progress,setProgress]=useState(false)
  const [issues,warn]=useState<string[]>([])
  const [revision,bump]=useState(0)
  const status=useQuery<Dict>('storage_status',{revision},progress?500:0)
  const v=status.data
  const locked=progress||status.loading||v?.status==='running'
  const inventory=useQuery<Dict>('storage_inventory',locked?null:{root:state.root})
  const d=inventory.data
  const items:Dict[]=d?.items||[]
  const options=[...new Set(items.map(i=>i.category))]
  const matching=items.filter(i=>(!free||i.cleanable) && (!filter||filter===i.category)
    && (i.name+' '+i.path+' '+i.category).toLowerCase().includes(query.toLowerCase().trim()))
    .sort((a,b)=>b.bytes-a.bytes)
  const offset=Math.min(index,Math.max(0,Math.floor((matching.length-1)/14)))*14
  const rows=matching.slice(offset,offset+14)
  const current=rows.find(i=>i.key===selected)||rows[0]
  const drive=state.hardware.disks.find(x=>state.root.toLowerCase().startsWith(x.path.toLowerCase()))
  const reload=()=>{check([]);inventory.reload();void refresh()}
  useEffect(()=>{
    if(v?.status==='running')setProgress(true)
    else if(v&&progress){setProgress(false);check([]);void refresh()}
  },[v?.status,progress,refresh])
  const summary=(d?.warnings||[]).concat(issues)
  return <Page title="Хранилище" className="storage" actions={<>
    <Button icon={RefreshCw} disabled={locked} onClick={reload}>Обновить</Button>
    <Button icon={ArchiveRestore} disabled={locked} onClick={()=>copy('import')}>Импорт библиотеки</Button>
    <Button icon={FolderSymlink} disabled={locked} onClick={()=>copy('copy')}>Перенести или скопировать</Button>
  </>}>
    {error&&<Notice tone="error">{error}</Notice>}
    {status.error&&<Notice tone="error">{status.error}</Notice>}
    {locked&&<Panel title={v?.stage||'Проверка библиотеки'}>
      <div className="stack">
        <code>{v?.destination}</code>
        <Meter label="Перенос" value={v?.total?v.done/v.total:undefined}/>
        <div className="split"><span>{bytes(v?.done)} из {bytes(v?.total)}</span>
          <Button icon={X} busy={busy} onClick={()=>run(()=>api('storage_cancel'))}>Остановить копирование</Button></div>
        <p className="secondary">Во время копирования студия приостанавливает запись изменений и запуск задач из очереди.</p>
      </div>
    </Panel>}
    {v?.status==='failed'&&<Notice tone="error">{v.error}</Notice>}
    {v?.status==='stopped'&&<Notice>Копирование отменено. Продолжаем работать с исходной библиотекой.</Notice>}
    {v?.result?.verified&&<Notice tone="ok"><div className="stack tight">
      <strong>{v.activated?'Библиотека переключена':'Копия сохранена'} · {num(v.result.count)} файлов</strong>
      <code>{v.result.destination}</code><small>Проверено по SHA-256 · {v.result.manifest_sha256}</small>
      <p>Исходная библиотека осталась в {v.result.source}</p></div></Notice>}
    {!!v?.previous&&!locked&&<div className="split">
      <small>Предыдущая библиотека · <code>{v.previous}</code></small>
      <Button icon={Undo2} onClick={()=>copy('return')}>Вернуться к библиотеке</Button>
    </div>}
    {inventory.loading&&<Loading text="Проверяем файлы и зависимости"/>}
    {inventory.error&&<Notice tone="error">{inventory.error}</Notice>}
    {!!summary.length&&<Notice tone="warn">{summary.map((w:string,i:number)=><p key={i}>{w}</p>)}</Notice>}
    {d&&<>
      <Panel>
        <div className="stack">
          <div className="split">
            <div className="row"><h2>{d.root}</h2><Reveal path={d.root}/></div>
            <span className="muted">{drive?bytes(drive.total)+' на диске '+drive.path:'Локальная библиотека'}</span>
          </div>
          {drive&&<Meter value={(drive.total-d.free)/drive.total} label="Занятая часть диска"/>}
          <div className="storage-summary">
            <div><small>Библиотека</small><strong>{bytes(d.bytes)}</strong></div>
            <div><small>Свободно на диске</small><strong>{bytes(d.free)}</strong></div>
            <div><small>Можно освободить</small><strong className="positive">{bytes(d.reclaimable)}</strong></div>
            <div><small>Резерв на диске</small><strong>{bytes(state.settings.disk_gb*2**30)}</strong></div>
          </div>
        </div>
      </Panel>
      {items.length===0?<Empty title="Библиотека пока пуста">После импорта или обучения здесь появятся данные, кэши, модели и связи между ними.</Empty>:<>
        <div className="storage-tools">
          <select aria-label="Категория файлов" value={filter} onChange={e=>{select(e.target.value);at(0)}}>
            <option value="">Все категории · {num(items.length)}</option>
            {options.map(s=><option value={s} key={s}>{s} · {num(items.filter(i=>i.category===s).length)}</option>)}
          </select>
          <input type="search" value={query} onChange={e=>{find(e.target.value);at(0)}} placeholder="Поиск по имени или пути" aria-label="Поиск по имени или пути"/>
          <Toggle checked={free} onChange={v=>{onlyFree(v);at(0)}}>Доступно для очистки</Toggle>
          <Button icon={Trash2} disabled={!checked.length} busy={busy} onClick={()=>run(async()=>{
            preview(await api('storage_preview',{keys:checked}))
          })}>Проверить удаление · {num(checked.length)}</Button>
        </div>
        <div className="storage-cols">
          <Panel title={'Объекты · '+num(matching.length)} actions={checked.length>0?<Button variant="ghost" onClick={()=>check([])}>Снять выбор</Button>:null}>
            <div className="stack">
              {rows.length?<div className="storage-rows">{rows.map(r=><div key={r.key} className={r.key===current?.key?'picked':''}>
                {r.cleanable?<input type="checkbox" checked={checked.includes(r.key)} aria-label={'Выбрать '+r.name}
                  onChange={e=>check(e.target.checked?[...checked,r.key]:checked.filter(k=>k!==r.key))}/>:<LockKeyhole aria-label="Защищено"/>}
                <button type="button" onClick={()=>pick(r.key)} aria-pressed={current?.key===r.key}>
                  <span><strong className="truncate">{r.name}</strong><small>{r.category}</small></span>
                  <span>{bytes(r.bytes)}</span>
                </button>
              </div>)}</div>:<Empty title="Нет подходящих объектов" actions={<Button onClick={()=>{onlyFree(false);find('');select('')}}>Сбросить фильтры</Button>}/>}
              {matching.length>14&&<div className="split"><Button icon={ArrowLeft} title="Назад" disabled={!offset} onClick={()=>at(offset/14-1)}/>
                <span>{offset+1}–{offset+rows.length} из {num(matching.length)}</span>
                <Button icon={ArrowRight} title="Вперёд" disabled={offset+rows.length>=matching.length} onClick={()=>at(offset/14+1)}/></div>}
              <small>Размер модели включает файлы её контрольных точек. При очистке каждый файл учитывается один раз.</small>
            </div>
          </Panel>
          {current&&<Panel title={current.name} actions={<Reveal path={current.path}/>} className="storage-detail">
            <div className="stack">
              <Readings rows={[[ 'Категория',current.category],['Размер',bytes(current.bytes)],['Файлов',num(current.files)],
                ['Создан',dateTime(current.created)],['Последнее использование',dateTime(current.last_used)]]}/>
              <div className="storage-path"><code>{current.path}</code><CopyButton text={current.path}/></div>
              {current.cleanable?<Notice tone="ok">Зависимостей не найдено. Перед удалением проверьте содержимое.</Notice>:
                <div className="stack tight"><h3>Что защищает объект</h3>{current.blocked.map((s:string,i:number)=>
                  <p className="secondary" key={i}>{s}</p>)}</div>}
              {!!current.dependencies.length&&<details className="fold"><summary>Связи · {num(current.dependencies.length)}</summary>
                <div className="stack tight">{current.dependencies.map((v:Dict)=><div key={v.id+v.kind}>
                  <strong>{v.name}</strong><p className="muted">{v.reason}</p></div>)}</div></details>}
            </div>
          </Panel>}
        </div>
      </>}
    </>}
    {(move==='copy'||move==='import')&&<Move importing={move==='import'} close={()=>copy('')} start={()=>{copy('');bump(n=>n+1);setProgress(true)}}/>}
    {move==='return'&&v?.previous&&<Modal title="Вернуться к предыдущей библиотеке" onClose={()=>copy('')} actions={<>
      <Button onClick={()=>copy('')} disabled={busy}>Отмена</Button>
      <Button variant="primary" busy={busy} onClick={()=>run(async()=>{
        await api('storage_return',{previous:v.previous,confirmed:true})
        copy('');await refresh();status.reload()
      })}>Открыть библиотеку</Button>
    </>}>
      <div className="stack">
        <code>{v.previous}</code>
        <p>Все изменения останутся в текущей папке. В предыдущей библиотеке запуск задач из очереди будет приостановлен.</p>
        {error&&<Notice tone="error">{error}</Notice>}
      </div>
    </Modal>}
    {plan&&<Removal plan={plan} close={()=>preview(undefined)} done={result=>{
      preview(undefined);reload();warn(result.warnings);toast('Освобождено · '+bytes(result.bytes))
    }}/>}
  </Page>
}
