import { useState } from 'react'
import { FileArchive, RefreshCw, ShieldCheck } from 'lucide-react'
import { api, bytes, useAction, useQuery, useStudio, type Dict } from '../studio'
import { Button, CopyButton, Loading, Notice, Panel, PathInput, Toggle } from '../ui'

function Component({component:c,refresh}:{component:Dict,refresh:()=>void}){
  const [path,choose] = useState('')
  const [accepted,approve] = useState(false)
  const {toast,state}=useStudio()
  const {run,busy,error}=useAction()
  const ready = c.status==='ready'
  return <section className="runtime-component stack tight">
    <h3>{c.kind==='llama'?'Генерация на CPU':'Конвертер для экспорта'}</h3>
    {ready ? <span className="row positive"><ShieldCheck/>Проверено</span> : c.reason &&
      <Notice tone={c.status==='missing'?'info':'warn'}>{c.reason}</Notice>}
    <details className="fold" open={c.status==='missing'}>
      <summary>Источник и контрольная сумма</summary>
      <div className="stack tight">
        <p>{c.license} · {c.size?bytes(c.size):'ZIP до '+bytes(c.size_limit)}</p>
        <div className="runtime-code"><code>{c.url}</code><CopyButton text={c.url}/></div>
        <div className="runtime-code"><code>SHA-256 · {c.sha256}</code><CopyButton text={c.sha256}/></div>
        <small>Свободное место с резервом · {bytes(Math.max(128*2**20,state.settings.disk_gb*2**30)+c.reserve+(c.size||c.size_limit))}</small>
      </div>
    </details>
    {c.status==='missing' && <>
      <PathInput label="Локальный ZIP" placeholder={c.filename} value={path} onChange={v=>{choose(v);approve(false)}}/>
      <Toggle checked={accepted} onChange={approve}>Я проверил источник и разрешаю добавить компонент.</Toggle>
      <div><Button icon={FileArchive} busy={busy} disabled={!accepted||!path.trim()} onClick={()=>run(async()=>{
        await api('runtime_install',{kind:c.kind,path:path.trim(),confirmed:true})
        choose('');approve(false);refresh()
        toast('Компонент проверен и добавлен.','ok')
      })}>Проверить и добавить</Button></div>
    </>}
    {error && <Notice tone="error">{error}</Notice>}
  </section>
}

export function RuntimePanel(){
  const {data,error,loading,reload}=useQuery<Dict>('runtime_info',{})
  return <Panel title="Поддержка GGUF" actions={<Button icon={RefreshCw} variant="ghost" onClick={reload}>Проверить компоненты</Button>}>
    <div className="stack">
      <p className="secondary">Движок llama.cpp и конвертер устанавливаются отдельно. Получите указанные архивы у разработчика и выберите их здесь. Студия сверит SHA-256. Веса модели в комплект не входят.</p>
      {loading&&<Loading/>}
      {error&&<Notice tone="error">{error}</Notice>}
      {data && <>
        <div className="runtime-code"><code>{data.folder}</code><CopyButton text={data.folder}/></div>
        <div className="grid2">{data.components.map((c:Dict)=><Component key={c.kind} component={c} refresh={reload}/>)}</div>
      </>}
    </div>
  </Panel>
}

export function RuntimeLink({info,conversion=false}:{info?:Dict,conversion?:boolean}){
  const {go}=useStudio()
  const local=useQuery<Dict>('runtime_info',info ? null : {})
  const missing = local.data?.components.find((c:Dict)=>(conversion||c.kind==='llama') && c.status!=='ready')
  const reason=info?.reason||missing?.reason||local.error
  if(!reason)return <span className="row positive">{local.loading?'Проверяем llama.cpp':'llama.cpp · проверено'}</span>
  return <div className="stack tight">
    <small>{reason}</small>
    <button className="text-link" type="button" onClick={()=>go('settings','models')}>Настроить поддержку GGUF</button>
  </div>
}
