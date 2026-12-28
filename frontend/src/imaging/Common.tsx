import { useState } from 'react'
import { ArrowRight, BookOpen, Check, ChevronLeft, ChevronRight, Download, FolderInput, Image as Picture, Layers, Play, RotateCw } from 'lucide-react'
import { active, byKind, bytes, dateTime, num, useAction, useQuery, useStudio, type Dict, type History, type Item, type Job } from '../studio'
import { Button, Empty, Field, Loading, Modal, Notice, PathInput, Readings, Toggle } from '../ui'
import { architectureTitle, type Context, type Run } from './flow'
import { CudaGuide } from '../reforge/CudaGuide'

export function Thumbnail({id, index = 0, size = 180, label = '', part = 'result'}: {
  id:string, index?:number, size?:number, label?:string, part?:string,
}) {
  const { data, error } = useQuery<{image:string | null}>('imaging_thumbnail', {id,index,size,part})
  return data?.image ? <img src={data.image} alt={label} loading="lazy"/> :
    <span className="im-no-picture" title={error || label}><Picture/></span>
}

export function DeviceField({value, choose}: {value:string, choose:(v:string)=>void}) {
  const { state } = useStudio()
  const card = state.hardware.gpus.find(g=>value==='cuda:'+g.index)
  const blocked = card?.training_blocked || card?.blocked
  const field = <Field label="Устройство" hint={blocked || (value==='cpu' ?
    'CPU использует оперативную память. Для первого опыта выберите небольшую сетку.' :
    card?'Для CUDA нужны свободная видеопамять и оперативная память компьютера.':
      'Эта видеокарта недоступна. Выберите CPU или другую видеокарту.')}>
    <select value={value} onChange={event=>choose(event.target.value)}>
      <option value="cpu">CPU</option>
      {value!=='cpu' && !card && <option value={value} disabled>{value} · недоступно</option>}
      {state.hardware.gpus.map(g=><option key={g.index} disabled={!!g.training_blocked || !!g.blocked}
        value={'cuda:'+g.index}>{g.name}{g.training_blocked || g.blocked ? ' · недоступно' : ''}</option>)}
    </select>
  </Field>
  return state.hardware.cpu_only && state.hardware.gpus.length
    ? <div className="stack tight">{field}<CudaGuide/></div> : field
}

export function VersionField({label, value, options, onChange, optional, hint}: {
  label:string, value:string, options:Item[], onChange:(id:string)=>void, optional?:string, hint?:string
}) {
  const counts = new Map<string,number>()
  for(const entry of options) counts.set(entry.name,(counts.get(entry.name)||0)+1)
  return <Field label={label} hint={hint}>
    <select value={value} required={!optional} onChange={e=>onChange(e.target.value)}>
      <option value="" disabled={!optional}>{optional || (options.length ? 'Выберите из списка' : 'Пока нет подходящих объектов')}</option>
      {options.map(m=><option key={m.id} value={m.id}>
        {m.name}{m.meta.adapter && !m.name.includes('LoRA') ? ' · LoRA':''}
        {(counts.get(m.name)||0)>1 ? ' · '+dateTime(m.created)+' · '+m.id.slice(0,6):''}
      </option>)}
    </select>
  </Field>
}

export function OpenModel({run,busy}:{run:Run,busy:boolean}) {
  const { state } = useStudio()
  const [dialog,show] = useState(false)
  const [path,update] = useState('')
  const [base,choose] = useState('')
  const {data:preview,error,loading,reload}=useQuery<Dict>('imaging_model_preview',dialog && path.trim()?{path:path.trim()}:null,0,350)
  const bases=byKind(state.items,'imaging_model').filter(m=>!m.meta.adapter && m.meta.sha256===preview?.base_hash)
  const room=preview && preview.disk_bytes+preview.reserve<=preview.free
  const ram=Math.min(state.hardware.ram.free*.92,(state.settings.ram_gb||Infinity)*2**30)
  const fits=preview && preview.ram_bytes<=ram
  const selected=preview?.rank ? bases.find(m=>m.id===base)?.id : null
  const ready=preview && !loading && !error && !busy && room && fits && (!preview.rank || selected)
  return <>
    <Button icon={FolderInput} onClick={()=>show(true)} disabled={busy}>Подключить модель</Button>
    {dialog && <Modal title="Локальная модель" onClose={()=>show(false)}
      actions={<><Button onClick={()=>show(false)}>Отмена</Button>
        <Button variant="primary" icon={Check} disabled={!ready} onClick={()=>{
          run('import',{source:'model',path:path.trim(),base:selected || null})
          show(false)
        }}>Проверить и добавить</Button></>}>
      <div className="stack">
        <p>Выберите папку экспорта Forge или совместимую папку DDPM. Веса будут проверены и скопированы в библиотеку.</p>
        <PathInput kind="folder" value={path} onChange={value=>{update(value);choose('')}} label="Папка с весами Safetensors"/>
        {loading && <Loading/>}
        {error && <Notice tone="warn">{error}</Notice>}
        {preview && <section className="panel stack tight im-model-preview">
          <div className="split">
            <strong>{architectureTitle(preview.architecture)} · {preview.width} × {preview.height}
              {preview.rank ? ' · LoRA · r = '+preview.rank:''}</strong>
            <Button icon={RotateCw} variant="ghost" disabled={busy} onClick={reload}>Обновить расчёт</Button>
          </div>
          <Readings rows={[
            ['Источник',preview.native?'Локальная папка Forge':'Локальная папка Diffusers'],
            ['Лицензия весов','Уточните у автора'],
            ['Параметры',num(preview.parameters)],
            ['Размер файла весов',bytes(preview.size)],
            ['Общий размер файлов',bytes(preview.source_bytes)],
            ['RAM · нужно / доступно',bytes(preview.ram_bytes)+' / '+bytes(ram)],
            ['На диске с резервом',bytes(preview.disk_bytes+preview.reserve)],
            ['Свободно на диске',bytes(preview.free)],
          ]}/>
          {!room && <Notice tone="warn">Для копии и резерва не хватает места. Освободите место на диске библиотеки и обновите расчёт.</Notice>}
          {!fits && <Notice tone="warn">Для проверки весов не хватает RAM. Освободите память или выберите меньшую модель.</Notice>}
        </section>}
        {!!preview?.rank && (bases.length ? <VersionField label="Основа для импорта LoRA" options={bases} value={selected||''}
          onChange={choose} hint="Для отдельного адаптера нужна та же версия весов, на которой он обучался."/> :
          <Notice tone="warn">Сначала подключите исходную модель этого адаптера. В библиотеке нет версии с подходящей контрольной суммой.</Notice>)}
        <details><summary>Совместимые форматы</summary>
          <p>Экспорт Forge Pixel, U-Net и DiT содержит manifest.json и model.safetensors. Сохраняйте папку encoder вместе с моделью. В отдельной LoRA веса находятся в adapter.safetensors.</p>
          <p>Для профиля Diffusers DDPM CIFAR-10 нужны config.json, scheduler_config.json и diffusion_pytorch_model.safetensors.</p>
          <p>DDPM создаёт изображения 32 × 32 без текста. Большие модели Stable Diffusion и файлы CKPT не поддерживаются.</p>
        </details>
        <small>Модель читается только с вашего диска. Проверьте происхождение и лицензию файлов до импорта.</small>
      </div>
    </Modal>}
  </>
}

export function ModelActions({model,ctx,onAdapt}:{model:Item,ctx:Context,onAdapt:()=>void}) {
  const {ws,run,busy} = ctx
  return <div className="row">
    {!model.meta.adapter && <Button data-learn="imaging-lora" icon={Layers} disabled={busy} onClick={onAdapt}>Обучить LoRA</Button>}
    <Button icon={Download} disabled={busy} onClick={()=>run('export',{item:model.id},model.name)}>
      {model.meta.adapter ? 'Экспорт LoRA' : 'Экспорт модели'}
    </Button>
    {model.meta.adapter && <Button disabled={busy} onClick={()=>run('export',
      {item:model.id,merge:true,adapter_scale:ws.options.adapter_scale},model.name)}>Объединить в копии</Button>}
  </div>
}

export function StartPanel({ctx,open}:{ctx:Context,open:(item:Item)=>void}) {
  const { state,language,target } = useStudio()
  const { ws,set,run,busy } = ctx
  const demo = useQuery<{images:string[]}>('imaging_demo',{})
  const [paths,files] = useState('')
  const [sidecars,check] = useState(false)
  const [maxImages,limit] = useState(100000)
  const [drag,dragging] = useState(false)
  const picker = useAction()
  const datasets = byKind(state.items,'imaging_dataset')
  const bases = byKind(state.items,'imaging_model').filter(m=>!m.meta.adapter)
  const prepared = paths.split(/\r?\n/).map(v=>v.trim()).filter(Boolean)
  const pick = (kind:'folder'|'files')=>picker.run(async()=>{
    const chosen = await window.forge?.pick(kind)
    if (chosen?.length) files(chosen.join('\n'))
  })
  return <>
    <div className="im-start">
      <section className={'panel im-import stack' + (drag ? ' im-drag' : '')} onDragOver={e=>{
        e.preventDefault(); dragging(true)
      }} onDragLeave={e=>{ if (!(e.relatedTarget instanceof Node) || !e.currentTarget.contains(e.relatedTarget)) dragging(false) }}
        onDrop={e=>{
          e.preventDefault(); dragging(false)
          const dropped=Array.from(e.dataTransfer.files)
          if (window.forge) void picker.run(async()=>files(dropped.map(f=>window.forge!.path(f)).filter(Boolean).join('\n')))
        }}>
        <div className="row"><FolderInput/><h2>Свои изображения</h2></div>
        <p className="secondary">Добавьте пейзажи, орнаменты или простые объекты. Модель свяжет их с подписями и тегами.</p>
        <Field label="Пути к файлам или папкам" hint="Один путь в строке. В поиск включены вложенные папки.">
          <textarea rows={3} value={paths} onChange={e=>files(e.target.value)}
            placeholder={window.forge ? 'Перетащите папку сюда' : 'По одному пути в строке'}/>
        </Field>
        {window.forge && <div className="row">
          <Button icon={FolderInput} disabled={picker.busy || busy} onClick={()=>pick('folder')}>Выбрать папку</Button>
          <Button icon={Picture} disabled={picker.busy || busy} onClick={()=>pick('files')}>Выбрать файлы</Button>
        </div>}
        {picker.error && <Notice tone="error">{picker.error}</Notice>}
        <Toggle checked={sidecars} onChange={check}
          hint="Для lake.png положите рядом lake.txt в UTF-8. До 512 символов и 8 КиБ на подпись.">
          Прочитать соседние подписи TXT с теми же именами
        </Toggle>
        <small>JPEG, PNG, BMP, WebP и статический GIF. До 24 Мп и 32 МиБ на файл. Для большого набора выберите папку.</small>
        <details>
          <summary>Ограничение на число изображений</summary>
          <Field label="Максимум за один импорт" hint="Защита от случайного выбора огромного каталога. Студия читает изображения с диска порциями.">
            <input type="number" min={1} max={2147483647} step={1} value={maxImages||''} onChange={e=>limit(e.target.valueAsNumber||0)}/>
          </Field>
        </details>
        <div className="im-bottom">
          <Button icon={ArrowRight} disabled={busy || !prepared.length || !ws.name.trim() || !Number.isInteger(maxImages) || maxImages<1 || maxImages>2147483647} onClick={()=>
            run('import',{source:'files',paths:prepared,sidecars,max_images:maxImages})}>Импортировать</Button>
        </div>
      </section>
      <section className="panel im-demo stack">
        <div className="row"><BookOpen/><h2>Цветные пейзажи</h2></div>
        <div className="im-landscapes" role="group" aria-label="Примеры учебного набора">
          {demo.loading && <Loading/>}
          {demo.error && <Notice tone="error">{demo.error}</Notice>}
          {demo.data?.images.map((image,i)=><img key={i} src={image} alt=""/>)}
        </div>
        <p>Начните с 54 синтетических пейзажей с подписями. На CPU можно обучить маленькую модель и увидеть, как она восстанавливает цвет и форму.</p>
        <small>Учебная модель создаёт небольшие изображения. На фотореализм и понимание произвольного текста она не рассчитана.</small>
        <div className="im-bottom">
          <Button variant="primary" icon={Play} data-learn="imaging-import" disabled={busy || !ws.name.trim()}
            onClick={()=>{
              const name = ws.name === 'Новый генератор' ? 'Цветные пейзажи' : ws.name
              const prompt = 'фиолетовые горы'
              set({name, train:{...ws.train,prompt}, options:{...ws.options,prompt}})
              run('import',{source:'demo',language},name)
            }}>Взять учебный набор</Button>
        </div>
      </section>
    </div>
    {target==='lora' && !bases.length && <Notice>Сначала обучите базовую модель или подключите готовую. Затем можно создать адаптер LoRA.</Notice>}
    <section className="panel im-existing stack">
      <div className="split"><h2>Из библиотеки</h2><OpenModel run={run} busy={busy}/></div>
      <div className="grid2">
        {!!datasets.length && <VersionField value="" label="Открыть набор" optional="Выберите набор изображений" options={datasets}
          onChange={id=>{const found=datasets.find(m=>m.id===id); if(found)open(found)}}/>}
        {!!bases.length && <VersionField value="" label="Создать изображение" optional="Выберите модель" options={byKind(state.items,'imaging_model')}
          onChange={id=>{const found=state.items.find(m=>m.id===id); if(found)open(found)}}/>}
      </div>
      {!datasets.length && !bases.length && <small>Здесь появятся сохранённые наборы изображений и версии генераторов.</small>}
    </section>
  </>
}

export function SamplePreview({job}:{job:Job}) {
  const [chosen,select] = useState<number>()
  const samples = useQuery<History>('history',{id:job.id,limit:2,status:job.status},active(job)?1200:0)
  const list = (samples.data || samples.previous)?.samples || []
  const position = list.findIndex(s=>s.step===chosen)
  const index = position<0 ? list.length-1 : position
  const sample = list[index]
  const image = useQuery<Dict>('imaging_sample',sample ? {id:job.id,step:sample.step}:null)
  if (samples.error || image.error) return <Notice tone="error">{samples.error || image.error}</Notice>
  if (!sample) return <Empty icon={Picture} title="Ждём первое изображение">
    {active(job) ? <>Предпросмотр каждые {num(job.params.preview_every)} шагов и в конце обучения.</> :
      'В этом запуске ещё нет готового изображения.'}</Empty>
  const frame = image.data?.image
  const label = sample.phase==='vae'?'Реконструкция VAE':sample.prompt || 'Из шума'
  return <>
    <div className="im-sample">{frame ? <img src={frame} alt={label}/> : <Loading/>}</div>
    <div className="split">
      <div><h3>{label}</h3><span className="secondary">Шаг {num(sample.step)}{sample.phase!=='vae' && <> · Seed {sample.seed}</>}</span></div>
      <div className="row">
        <Button title="Предыдущий кадр" icon={ChevronLeft} disabled={index<=0} onClick={()=>select(list[index-1].step)}/>
        <Button title="Следующий кадр" icon={ChevronRight} disabled={index>=list.length-1} onClick={()=>select(list[index+1].step)}/>
        <Button title="Последний кадр" icon={RotateCw} disabled={chosen===undefined} onClick={()=>select(undefined)}/>
      </div>
    </div>
  </>
}
