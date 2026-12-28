import { Cpu, Gauge, Layers, Leaf, Play, Sparkles } from 'lucide-react'
import { byKind, bytes, num, useQuery, useStudio, type Dict, type Item } from '../studio'
import { Button, Field, Loading, Notice, NumberField, Panel, Readings, Toggle } from '../ui'
import { DeviceField, Thumbnail, VersionField } from './Common'
import { architectures, architectureTitle, newArchitecture, scalable, transfer, type Catalog, type Context } from './flow'
import { Blueprint, BlueprintSummary, ComponentTraining } from './Blueprint'

const profiles = [
  {id:'quick',label:'Быстрый эксперимент',icon:Gauge,options:{width:24,height:16,hidden:64,steps:60,batch_size:4,preview_every:20,save_every:30,accumulation:1,checkpointing:false}},
  {id:'low',label:'Экономия памяти',icon:Leaf,options:{width:24,height:16,hidden:64,steps:120,batch_size:2,preview_every:30,save_every:40,accumulation:2,checkpointing:true}},
  {id:'balanced',label:'Сбалансированный',icon:Layers,options:{width:32,height:24,hidden:128,steps:180,batch_size:8,preview_every:30,save_every:50,accumulation:1,checkpointing:false}},
  {id:'quality',label:'Высокое качество',icon:Sparkles,options:{width:48,height:32,hidden:192,steps:600,batch_size:12,preview_every:75,save_every:100,accumulation:1,checkpointing:false}},
]

export default function TrainSettings({ctx,data}:{ctx:Context,data:Item}) {
  const { ws,set,run,busy } = ctx
  const { state,expert,setExpert } = useStudio()
  const { items,hardware } = state
  const bases = byKind(items,'imaging_model').filter(m=>!m.meta.adapter)
  const unconditional=bases.filter(m=>scalable(m.meta.architecture)&&m.meta.config.text_encoder==='none')
  const p = ws.train
  const base = bases.find(it=>it.id===p.base)
  const ddpm = base?.meta.architecture===architectures.ddpm
  const custom = scalable(p.architecture)
  const text = !ddpm && !(custom && p.text_encoder==='none')
  const target = hardware.gpus.find(g=>p.device==='cuda:'+g.index)
  const patch = (change:Dict, preset?:string)=>set({train:{...p,...change},preset:preset??ws.preset})
  const chooseMode = (mode:string)=>{
    if(p.mode===mode)return
    const options=mode==='condition'?unconditional:bases
    const selected = options.find(m=>m.id===p.base)||options[0]
    if(mode==='scratch'){
      const current=custom?p.architecture:data.meta.captioned?architectures.native:architectures.unet
      patch({...newArchitecture(current,!!data.meta.captioned),device:p.device,precision:p.precision,prompt:p.prompt},'balanced')
    }else if(selected) patch(transfer(selected,mode),'balanced')
  }
  const automatic = ws.preset!=='manual'
  const params = {...p,dataset:data.id}
  const needsBase = p.mode!=='scratch' && !base
  const needsText = text && !data.meta.captioned
  const needsEncoder = (p.mode==='scratch'||p.mode==='condition') && p.text_encoder==='external' && !p.encoder_id
  const missingRate = custom && p.mode!=='lora' && (
    text && p.text_encoder!=='hash' && !p.freeze_text && Number.isNaN(p.lr_text) ||
    text && !p.freeze_bridge && Number.isNaN(p.lr_bridge) ||
    p.vae && !p.freeze_vae && Number.isNaN(p.lr_vae))
  const catalog = useQuery<Catalog>('imaging_dataset',{id:data.id})
  const examples = [...new Set(catalog.data?.rows.map(r=>r.caption || r.tags.join(' ')).filter(Boolean))].slice(0,4)
  const plan = useQuery<Dict>('imaging_estimate',needsBase||needsText||needsEncoder||missingRate ? null : {...params,automatic},0,180)
  const estimate = plan.data
  const batch=estimate?.batch_size || p.batch_size
  const ready={...params,batch_size:batch}
  const gib=2**30
  const normalized=(path:string)=>path.replaceAll('\\','/').replace(/\/?$/,'/').toLowerCase()
  const volume=hardware.disks.filter(d=>normalized(state.root).startsWith(normalized(d.path)))
    .sort((a,b)=>b.path.length-a.path.length)[0]
  const issue=estimate && [
    {key:'RAM',need:estimate.ram_bytes,free:Math.min(hardware.ram.free*.92,(state.settings.ram_gb||Infinity)*gib)},
    {key:'VRAM',need:estimate.vram_bytes,free:Math.min(target?.free||0,(state.settings.vram_gb||Infinity)*gib)},
    {key:'На диске',disk:true,need:estimate.disk_bytes,free:Math.max(0,(volume?.free??Infinity)-(state.settings.disk_gb||0)*gib)},
  ].find(x=>x.need>x.free)
  const deviceIssue=p.device!=='cpu' && (!target ? 'Эта видеокарта недоступна. Выберите CPU или другую видеокарту.' :
    target.blocked || target.training_blocked)
  const blocked = issue || deviceIssue
  const dimensions = p.mode==='scratch'?p:base?.meta.config
  const designer={p,patch,busy,captioned:!!data.meta.captioned,scope:[data.id,p.mode,p.base,p.architecture].join('/')}
  const modes=unconditional.length?['scratch','finetune','lora','condition']:['scratch','finetune','lora']
  const field = (key:string,label:string,min:number,max:number,step:number|'any'=1,hint?:string)=>
    <NumberField label={label} min={min} max={max} step={step} value={p[key]} hint={hint} onChange={v=>patch({[key]:v},'manual')}/>
  return <div className="im-settings">
    <div className="stack">
      <Panel title="Что обучаем">
        <div className={'im-modes'+(modes.length===4?' im-four':'')} role="group" aria-label="Режим обучения">
          {modes.map((id,i)=><button type="button" key={id} data-design={'mode-'+id}
            data-learn={id==='lora'?'imaging-lora':undefined} aria-pressed={p.mode===id}
            disabled={i>0 && !bases.length} onClick={()=>chooseMode(id)}>
            <strong>{['С нуля','Дообучение','LoRA','Добавить текст'][i]}</strong>
            <small>{['Новая модель','Новая версия весов','Только адаптер','Мост к энкодеру'][i]}</small>
          </button>)}
        </div>
        {!bases.length && <p className="muted small im-hint">Дообучение и LoRA доступны после создания или подключения базовой модели.</p>}
        {p.mode!=='scratch' && <div className="stack im-hint">
          <VersionField label="Базовая модель" options={p.mode==='condition'?unconditional:bases} value={p.base||''}
            hint="Из выбранной версии берутся веса и размеры сети. Новое обучение начнётся с отдельным оптимизатором."
            onChange={id=>{
              const next=bases.find(m=>m.id===id)
              if(next)patch(transfer(next,p.mode),'balanced')
            }}/>
          {p.mode==='lora' && <p className="muted">Исходная модель останется без изменений. Адаптер хранится отдельно и подключается при генерации.</p>}
          {ddpm && <Notice tone="warn">Модель DDPM не использует текст. Для её обучения требуется больше памяти и времени. Начните с короткого опыта.</Notice>}
        </div>}
      </Panel>
      <Blueprint {...designer}/>
      <ComponentTraining {...designer}/>
      <Panel title="Параметры" className="im-params">
        <div className="stack">
          <div className="im-presets">
            {profiles.map(({id,icon:Icon,label,options})=><button type="button" key={id} aria-pressed={ws.preset===id}
              onClick={()=>{
                const {width,height,hidden,...limits}=options
                patch(custom||base ? {...limits,snapshot_step:0,vae_steps:Math.min(p.vae_steps,limits.steps-1)} :
                  {...limits,width,height,hidden,snapshot_step:0},id)
              }}><Icon/><span>{label}</span></button>)}
          </div>
          <small>{automatic ?
            'Профиль уменьшит батч при нехватке памяти. Итоговый размер указан в оценке ресурсов.' :
            'Задан ручной размер батча. Чтобы вернуть автоподбор, выберите профиль.'}</small>
          <div className="grid2">
            <DeviceField value={p.device} choose={device=>patch({device,precision:device==='cpu'?'fp32':'bf16'})}/>
            {field('steps','Шаги обучения',1,2147483647,1,'Сколько раз модель обновит веса. Слишком много шагов может привести к запоминанию примеров.')}
          </div>
          {text && <>
            <Field label="Подпись для предпросмотра" hint="Сравниваем изображения с одинаковым начальным числом.">
              <input maxLength={512} placeholder={examples[0] || 'Первая подпись набора'} value={p.prompt}
                onChange={e=>patch({prompt:e.target.value})}/>
            </Field>
            <div className="row">{examples.map(text=><button className="im-token" key={text} type="button"
              onClick={()=>patch({prompt:text.slice(0,512)})}>{text}</button>)}</div>
          </>}
          {!expert && <Button variant="ghost" onClick={()=>setExpert(true)}>Открыть профессиональные настройки</Button>}
          {expert && <div className="stack im-expert">
            {p.mode==='scratch' && !custom && <div className="grid3">
              {field('width','Ширина сетки',16,48,8,'Число точек по горизонтали до масштабирования.')}
              {field('height','Высота сетки',16,48,8,'Число точек по вертикали до масштабирования.')}
              {field('hidden','Ширина сети',64,256,32,'Больше скрытых признаков повышают ёмкость сети и расход памяти.')}
            </div>}
            <div className="grid2">
              <Field label="Оптимизатор" hint={p.optimizer==='adamw' ?
                'AdamW подстраивает шаг для каждого веса и хранит две оценки градиентов.' :
                'SGD с инерцией накапливает направление обновлений и хранит меньше данных, чем AdamW.'}>
                <select value={p.optimizer} onChange={e=>patch({optimizer:e.target.value},'manual')}>
                <option value="adamw">AdamW</option><option value="sgd">SGD + momentum</option>
              </select></Field>
              <Field label="Расписание темпа" hint={p.schedule==='constant' ?
                'Темп каждого компонента остаётся постоянным.' :
                'Темп падает до 8 % начального за фазу из двух или более шагов. Для генератора после VAE отсчёт начинается заново.'}>
                <select value={p.schedule} onChange={e=>patch({schedule:e.target.value},'manual')}>
                <option value="cosine">Косинусное</option><option value="linear">Линейное</option><option value="constant">Постоянное</option>
              </select></Field>
              {field('lr','Скорость обучения',1e-10,1,'any','Размер изменения весов. При нестабильной ошибке уменьшите значение.')}
              <Field label="Точность" hint={p.device==='cpu' ? 'На CPU используется FP32. Для смешанной точности нужна совместимая видеокарта.' :
                'BF16 и FP16 сокращают объём части вычислений. При нестабильной ошибке вернитесь к FP32.'}>
                <select value={p.precision} disabled={p.device==='cpu'} onChange={e=>patch({precision:e.target.value},'manual')}>
                <option value="fp32">FP32</option><option value="bf16">BF16</option><option value="fp16">FP16</option>
              </select></Field>
              {field('batch_size','Размер батча',1,2147483647,1,'Сколько изображений обрабатывается вместе. Больший батч требует больше памяти.')}
              {field('accumulation','Накопление градиентов',1,2147483647,1,'Сколько батчей объединяется для одного обновления весов.')}
              {field('preview_every','Предпросмотр каждые N шагов',1,2147483647,1,'Как часто рисовать пример и измерять ошибку на отложенных данных.')}
              {field('save_every','Сохранять каждые N шагов',1,2147483647,1,'Хранятся две последние точки с состоянием оптимизатора.')}
              {field('snapshot_step','Отдельная версия на шаге',0,Math.max(0,p.steps-1),1,'Ноль отключает дополнительную копию. Эту версию можно открыть в библиотеке и дообучить независимо.')}
              {!ddpm && field('sample_steps','Шаги генерации предпросмотра',1,1000,1,'Чем больше шагов, тем дольше создаётся пример.')}
              {field('validation_percent','Доля проверки, %',0,50,1,'Эта часть набора исключена из обучения. Ноль отключает проверку.')}
              {field('validation_examples','Примеров на проверке',1,2147483647,1,'За один замер берём до указанного числа кадров по одному. Большая выборка увеличивает время проверки.')}
              {text && field('caption_dropout','Доля пустых описаний',0,.99,.01,'Передаём часть примеров без текста, чтобы при генерации регулировать силу подсказки.')}
              {field('seed','Начальное число',0,2**32-1,1,'Определяет начальные веса новых слоёв, перемешивание примеров и шум.')}
              {field('threads','Потоки CPU',1,256,1,'Уменьшите число потоков, если компьютер медленно отвечает.')}
              {p.mode==='lora' && field('rank','Ранг LoRA',1,2147483647,1,'Больше ранг — больше обучаемых весов адаптера и выше расход памяти.')}
            </div>
            <Toggle checked={p.checkpointing} onChange={v=>patch({checkpointing:v},'manual')}
              hint="При обратном проходе часть вычислений повторяется для экономии памяти.">Пересчитывать активации</Toggle>
          </div>}
        </div>
      </Panel>
    </div>
    <aside className="panel stack im-estimate">
      <div className="im-selected-data">
        <Thumbnail id={data.id}/><div><h3>{data.name}</h3><span className="secondary">{num(data.meta.count)} изображений</span></div>
      </div>
      <hr/>
      {plan.error && <Notice tone="error">{plan.error}</Notice>}
      {needsBase && <Notice tone="warn">Выберите базовую модель.</Notice>}
      {needsText && <Notice tone="warn">Для этого режима нужны подписи или теги. Вернитесь к данным, добавьте подписи либо выберите другой набор.</Notice>}
      {needsEncoder && <Notice>Выберите текстовый энкодер из библиотеки или подключите его с локального диска.</Notice>}
      {missingRate && <Notice tone="warn">Введите темп компонента или верните общий темп.</Notice>}
      {deviceIssue ? <Notice tone="warn">{deviceIssue}</Notice> : issue && <Notice tone="warn">
        <strong>{issue.key} · нужно {bytes(issue.need)}, доступно {bytes(issue.free)}</strong><br/>
        {issue.disk ? 'Недостаточно места после вычета резерва. Освободите место в хранилище или уменьшите модель.' :
          issue.key==='VRAM' ? 'Недостаточно видеопамяти с учётом лимита. Уменьшите батч, включите пересчёт активаций или выберите CPU.' :
          'Недостаточно оперативной памяти с учётом лимита. Закройте другие задачи, уменьшите батч или выберите меньшую модель.'}
      </Notice>}
      {custom && estimate && <BlueprintSummary p={p} plan={estimate}/>}
      <div className="row"><Cpu/><h2>Оценка ресурсов</h2></div>
      {estimate ? <Readings rows={[
        ['Архитектура',architectureTitle(p.architecture)],
        ['Сетка модели',dimensions.width+' × '+dimensions.height],
        ['Всего параметров',num(estimate.parameters)],
        ['Обучаемых',num(estimate.trainable)],
        [automatic?'Батч · авто':'Батч',num(batch)],
        ['Примеров на шаг',num(batch*p.accumulation)],
        ['RAM',bytes(estimate.ram_bytes)],
        ...(estimate.vram_bytes?[['VRAM',bytes(estimate.vram_bytes)] as [string,string]]:[]),
        ['На диске',bytes(estimate.disk_bytes)],
      ]}/> : plan.loading ? <Loading/>:null}
      {expert && custom && estimate ? <details className="im-plan">
        <summary>Как рассчитана память</summary>
        <Readings rows={[
          ['Токены зрительного внимания', estimate.tokens ? num(estimate.tokens) : '—'],
          ['Активации на изображение',bytes(estimate.activation_per_image)],
          ['Индексы набора в RAM',bytes(estimate.index_bytes)],
          ['Входной батч в RAM',bytes(estimate.input_batch_bytes)],
          ['Одна контрольная точка',bytes(estimate.checkpoint_bytes)],
        ]}/>
        <small>В расчёт входят веса, градиенты, оптимизатор, промежуточные тензоры и временные копии. Внимание может потребовать память пропорционально квадрату числа токенов. Фактический расход зависит от устройства и библиотек.</small>
      </details> :
        <small>Оценка зависит от устройства и библиотек. Размер итогового PNG можно изменить после обучения. Сетка задаёт фактическую детализацию модели.</small>}
      {custom && <details className="im-plan">
        <summary>Как начать на домашнем ПК</summary>
        <p>Проверьте 2–5 шагов на сетке 16 × 16 или 32 × 32 с батчем 1. Большие модели с нуля требуют много памяти, данных и времени.</p>
        <small>Для экономии памяти уменьшите батч и включите пересчёт активаций. На готовой модели можно обучать только LoRA или новый мост.</small>
      </details>}
      <Button variant="primary" icon={Play} data-learn="imaging-start" disabled={busy || !!blocked || !estimate || !ws.name.trim() || needsBase}
        onClick={()=>run('train',ready)}>{p.mode==='lora'?'Обучить LoRA':'Начать обучение'}</Button>
      <Button variant="ghost" onClick={()=>set({step:1})}>Вернуться к данным</Button>
    </aside>
  </div>
}
