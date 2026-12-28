import { useEffect, useRef, useState } from 'react'
import { CheckCircle, FolderOpen, Network, RefreshCw } from 'lucide-react'
import { active, api, bytes, num, useAction, useQuery, useStudio, type Dict } from '../studio'
import { Button, Field, JobProgress, Loading, Modal, Notice, PathInput, Readings } from '../ui'
import { useDraft } from '../reforge/useDraft'

type Props={value?:string|null, onChange:(id:string,spec:Dict|null)=>void,disabled?:boolean,scope:string,hash?:string}

export default function EncoderPicker({value,onChange,disabled,scope,hash}:Props) {
  const {state,submit}=useStudio()
  const [dialog,open]=useState(false)
  const [path,input]=useDraft('imaging:encoder-path:'+scope,'')
  const [jobId,setJob]=useDraft('imaging:encoder-import:'+scope,'')
  const task=state.jobs.find(row=>row.id===jobId)
  const [selection,choose]=useState(value||'')
  const {busy,run,error}=useAction()
  const {data:preview,error:warning,loading,reload}=useQuery<Dict>('imaging_encoder_preview',dialog&&path.trim()?{path:path.trim()}:null,0,350)
  const details=useQuery<Dict>('imaging_encoder_info',value?{id:value}:null)
  const onChangeRef=useRef(onChange)
  onChangeRef.current=onChange
  const attached=useRef(true)
  useEffect(()=>{attached.current=true;return ()=>{attached.current=false}},[])
  useEffect(()=>{choose(value||'')},[value])
  useEffect(()=>{
    if(task?.status==='completed'){
      const id=task.result.item_id
      const item=state.items.find(i=>i.kind==='imaging_encoder' && i.id===id)
      if(!item)return
      setJob('')
      choose(id)
      onChangeRef.current(id,item.meta.spec)
      open(false)
    }
  },[task,state.items,setJob])
  const pick=(id:string)=>run(async()=>{
    choose(id)
    if(!id){onChange('',null);return}
    try{
      const current=await api<Dict>('imaging_encoder_info',{id})
      if(!attached.current)return
      onChangeRef.current(id,current)
      if(value===id)details.reload()
    }
    catch(e){
      if(!attached.current)return
      choose('')
      onChangeRef.current('',null)
      throw e
    }
  })
  const saving=busy||!!task&&active(task)
  const imported=state.items.filter(item=>item.kind==='imaging_encoder')
  const native=state.items.filter(item=>item.kind==='model'&&!item.meta.draft&&!item.meta.inference_only&&
    !item.meta.adapter&&!item.meta.quantization)
  return <section className="im-encoder stack tight" data-learn="image-encoder">
    <Field label="Локальный энкодер" hint="Forge использует последний сохранённый набор весов языковой модели. Для LoRA сначала экспортируйте объединённую копию.">
      <select value={selection} disabled={disabled||saving} onChange={e=>pick(e.target.value)}>
        <option value="">Выберите совместимую модель</option>
        {!!imported.length && <optgroup label="Импортированные энкодеры">{imported.map(item=>
          <option value={item.id} key={item.id}>{item.name} · {num(item.meta.parameters)}</option>)}</optgroup>}
        {!!native.length && <optgroup label="Языковые модели Forge">{native.map(item=>
          <option value={item.id} key={item.id}>{item.name}</option>)}</optgroup>}
      </select>
    </Field>
    {(error || details.error) && <Notice tone="error">{error||details.error}</Notice>}
    {details.data && <div className="row">
      <Network/><span>{details.data.name}</span>
      <small>{num(details.data.parameters)} параметров · {num(details.data.context)} токенов</small>
      {value && details.data.kind==='forge' && <Button variant="ghost" icon={RefreshCw}
        disabled={disabled||saving} onClick={()=>pick(value)}>Выбрать последнюю версию</Button>}
    </div>}
    {hash && details.data && details.data.sha256!==hash &&
      <Notice tone="warn">Энкодер изменился. Выберите актуальную версию, чтобы пересчитать параметры.</Notice>}
    <div><Button icon={FolderOpen} disabled={disabled} onClick={()=>open(true)}>Подключить энкодер</Button></div>
    {!dialog && task && <JobProgress id={task.id} compact/>}
    {dialog && <Modal title="Подключить текстовый энкодер" onClose={()=>open(false)} actions={<>
      <Button onClick={()=>open(false)}>{saving?'Свернуть':'Отмена'}</Button>
      <Button variant="primary" icon={CheckCircle} disabled={!preview?.fits || saving || !!warning || !!disabled} onClick={()=>{
        if(!preview)return
        run(async()=>{
          const job=await submit('imaging_encoder_import',preview.name,{path:path.trim(),source_key:preview.source_key})
          setJob(job.id)
        })
      }}>Проверить и добавить</Button></>}>
      <div className="stack">
        <p>Выберите текстовую часть CLIP, T5 Encoder или BERT. Нужны config.json, один файл model.safetensors и tokenizer.json. Для T5 также подойдёт spiece.model или tokenizer.model.</p>
        <PathInput kind="folder" value={path} onChange={input} label="Папка текстового энкодера"/>
        <small>Файлы будут проверены и скопированы в вашу библиотеку. Разрешение на использование и распространение весов определяется их лицензией.</small>
        {loading && <Loading/>}
        {warning && <Notice tone="warn">{warning}</Notice>}
        {preview && <div className="panel stack tight im-encoder-plan">
          <div className="split">
            <strong>{preview.name}</strong>
            <Button icon={RefreshCw} variant="ghost" disabled={saving} onClick={reload}>Обновить расчёт</Button>
          </div>
          <span>{num(preview.parameters)} параметров · {num(preview.context)} токенов</span>
          <Readings rows={[
            ['Источник','Локальная папка'],
            ['Лицензия весов','Уточните у автора'],
            ['Словарь',preview.tokenizer+' · '+bytes(preview.tokenizer_bytes)],
            ['Размер файлов',bytes(preview.source_bytes)],
            ['RAM · нужно / доступно',bytes(preview.ram)+' / '+bytes(preview.ram_limit)],
            ['Диск · нужно / доступно',bytes(preview.disk)+' / '+bytes(Math.max(0,preview.free-preview.reserve))],
            ['Резерв на диске',bytes(preview.reserve)],
          ]}/>
          {preview.ram>=preview.ram_limit && <Notice tone="warn">Для проверки энкодера не хватает RAM. Закройте другие задачи или выберите меньший энкодер.</Notice>}
          {preview.disk+preview.reserve>preview.free && <Notice tone="warn">Для копии и резерва не хватает места. Освободите место на диске библиотеки и обновите расчёт.</Notice>}
          <small>Здесь учтены размеры файлов и настройки модели. Полная проверка весов и словаря пройдёт при добавлении.</small>
        </div>}
        {task && <JobProgress id={task.id} compact/>}
        {error && <Notice tone="error">{error}</Notice>}
      </div>
    </Modal>}
  </section>
}
