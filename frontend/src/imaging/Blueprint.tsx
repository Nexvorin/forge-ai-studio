import { Box, BrainCircuit, Component, Layers3, Network, ScanText, Waves } from 'lucide-react'
import { num, type Dict } from '../studio'
import { Button, Field, Notice, NumberField, Panel, Toggle } from '../ui'
import { architectureTitle, architectures, newArchitecture, scalable } from './flow'
import EncoderPicker from './EncoderPicker'

type Options = { p:Dict, patch:(change:Dict,preset?:string)=>void, busy:boolean, captioned:boolean, scope:string }

const maximum = 2147483647
const encoderName = (c:Dict)=>c.text_encoder==='external' ? c.encoder?.name || 'Локальный энкодер' :
  c.text_encoder==='hash' ? 'Хеширование слов' : c.text_encoder==='none' ? 'Без текста' : 'Transformer · UTF-8'
const bridgeName = (c:Dict)=>c.bridge==='tokens'?'Потокенное cross-attention':c.bridge==='attention'?'Cross-attention':'Проекция'

function TextDesign({p,patch,busy,scope}:Options) {
  const attachment=p.mode==='condition'
  const encoders:Record<string,string>={
    none:'Генератор учится на изображениях без подписей. Текст можно подключить к сохранённой версии позже.',
    external:'Подключите сохранённые веса и словарь. Длинные описания обрезаются до контекста энкодера.',
    transformer:p.freeze_text ? 'Случайные признаки фиксированы. Для понимания новых описаний обучайте энкодер или подключите готовый.' :
      'Обучаемый Transformer читает байты UTF-8 и учитывает порядок символов в пределах контекста.',
    hash:'1 024 признака по словам. Порядок слов не учитывается. Разные слова могут попасть в один признак.',
  }
  const bridgeHint=p.bridge==='tokens' ?
    'Каждый участок изображения выбирает значимые токены текста. Связь встроена в каждый блок DiT или на уровнях U-Net. Больше токенов и крупнее сетка — выше расход памяти.' :
    p.bridge==='attention' ? (p.text_encoder==='hash' ?
      'Хеширование даёт один вектор. Мост строит по нему сетку признаков без выбора отдельных слов.' :
      'На каждом шаге запрос по времени выбирает признаки текста. Мост управляет блоками и положением признаков перед выходным слоем.') :
      'Мост проецирует средние признаки текста в управляющий вектор блоков генератора.'
  const field=(key:string,label:string,min=1,step=1,hint?:string)=>
    <NumberField label={label} value={p[key]} min={min} max={maximum} step={step} hint={hint} onChange={v=>patch({[key]:v})}/>
  return <section className="im-unit stack">
    <div className="row"><ScanText/><h3>Текстовый энкодер</h3></div>
    <Field label="Обработка описания" hint={encoders[p.text_encoder]}>
      <select value={p.text_encoder} data-design="encoder" onChange={e=>{
        const text_encoder=e.target.value
        patch({text_encoder,encoder_id:null,encoder_sha256:null,encoder:null,
          freeze_text:text_encoder==='external'||attachment,bridge:text_encoder==='hash'?'projection':
            p.bridge==='tokens' && text_encoder!=='none'?'tokens':'attention'})
      }}>
        {!attachment && <option value="none">Без текста · только изображения</option>}
        <option value="transformer">Transformer · UTF-8</option>
        <option value="hash">Хеширование слов</option>
        <option value="external">Локальная модель · CLIP, T5, BERT, Forge</option>
      </select>
    </Field>
    {p.text_encoder!=='none' &&
      <>
        {p.text_encoder==='external' && <EncoderPicker key={scope} scope={scope} hash={p.encoder_sha256}
          value={p.encoder_id||''} disabled={busy}
          onChange={(id,spec)=>patch({encoder_id:id||null,encoder_sha256:spec?.sha256||null,encoder:spec})}/>}
        {p.text_encoder==='transformer' && <>
          <div className="grid2">
            {field('text_width','Ширина текста',4,2,'Число признаков одного токена. Выберите чётное значение.')}
            {field('text_depth','Слои энкодера',1,1,'Больше слоёв позволяют учитывать сложные связи слов и требуют больше памяти.')}
            {field('text_heads','Головы энкодера',1,1,'Параллельные группы внимания. Ширина текста должна делиться на их число.')}
            {field('context','Контекст в байтах',2,1,'Включает один начальный токен. Для кириллицы обычно требуется несколько байтов на букву.')}
          </div>
        </>}
        <div className="row"><Network/><h3>Связь текста и изображения</h3></div>
        <Field label="Механизм связи" hint={bridgeHint}>
          <select value={p.bridge} data-design="bridge" onChange={e=>patch({bridge:e.target.value})}>
            <option value="projection">Проекция</option>
            <option value="attention">Cross-attention</option>
            {p.text_encoder!=='hash' && <option value="tokens">Потокенное cross-attention</option>}
          </select>
        </Field>
        <div className="grid2">
          {field('bridge_width','Ширина моста',1,1,'Число признаков, через которые текст влияет на генератор.')}
          {p.bridge==='attention' && field('bridge_grid','Сторона сетки управления',1,1,
            'Сетка задаёт расположение признаков перед выходным слоем. Увеличение стороны повышает расход памяти.')}
          {p.bridge==='tokens' && field('cross_heads','Головы моста',1,1,
            'Ширина моста должна делиться на число голов. Каждая голова использует свою часть признаков.')}
        </div>
        {p.bridge==='tokens' && p.architecture===architectures.unet && p.levels>1 &&
          <Toggle checked={p.cross_full} onChange={cross_full=>patch({cross_full})}
            hint="Отключите для экономии памяти. На меньших сетках и в центральном блоке внимание сохранится.">
            Внимание на полной сетке U-Net
          </Toggle>}
        {attachment && <Notice>Выход нового моста начинается с нуля. До первого обновления весов исходный генератор сохраняет прежний ответ.</Notice>}
      </>}
  </section>
}

function VisualDesign({p,patch}:Options) {
  const dit=p.architecture===architectures.dit
  const field=(key:string,label:string,min=1,step=1,hint?:string,max=maximum)=>
    <NumberField label={label} value={p[key]} min={min} max={max} step={step} hint={hint}
      onChange={v=>patch(key==='levels' && v===1?{levels:v,cross_full:true}:{[key]:v})}/>
  return <>
    <section className="im-unit stack">
      <div className="row"><BrainCircuit/><h3>{dit?'Diffusion Transformer':'U-Net'}</h3></div>
      <Field label="Цель обучения" hint={p.objective==='flow'?'Модель предсказывает скорость перехода между изображением и шумом.':'Модель учится предсказывать шум, добавленный к изображению или латентам.'}>
        <select value={p.objective} data-design="objective" onChange={e=>patch({objective:e.target.value})}>
          <option value="diffusion">Диффузия · ε</option>
          <option value="flow">Flow Matching</option>
        </select>
      </Field>
      <div className="grid2">
        {field('width','Ширина изображения',8,1,'Ширина учебного кадра в пикселях. При несовпадении пропорций кадр обрезается по центру.',16384)}
        {field('height','Высота изображения',8,1,'Высота учебного кадра в пикселях. Площадь ограничена 24 мегапикселями.',16384)}
        {field('hidden',dit?'Ширина DiT':'Начальные каналы',4,4,
          dit?'Число признаков на патч, кратное четырём.':'Число признаков на первом уровне, кратное четырём.')}
        {field('depth',dit?'Слои Transformer':'Блоки на уровень',1,1,
          dit?'Сколько раз модель уточняет связь между патчами.':'Сколько блоков подряд обрабатывают каждую сетку.')}
        {dit ? field('patch','Сторона патча',1,1,'Должна делить обе стороны сетки. Меньший патч увеличивает число токенов.') :
          field('levels','Уровни U-Net',1,1,'На каждом переходе размер сторон уменьшается вдвое, а число каналов удваивается.')}
        {field('heads','Головы внимания',dit?1:0,1,dit?'Ширина DiT должна делиться на число голов.':'Ноль отключает самовнимание в центральном блоке.')}
        {dit && field('mlp_ratio','Расширение MLP',1,1,'Этот множитель задаёт ширину промежуточного слоя внутри каждого блока.')}
      </div>
    </section>
    <section className="im-unit stack">
      <div className="row"><Box/><h3>Пространство изображения</h3></div>
      <Toggle checked={p.vae} onChange={value=>patch({vae:value,vae_steps:0,freeze_vae:false})}
        hint="VAE учится сжимать и восстанавливать изображения. Слишком сильное сжатие сглаживает детали.">
        Сжимать изображения с помощью VAE
      </Toggle>
      {p.vae ? <div className="grid2" data-design="vae">
        {field('vae_width','Начальные каналы VAE',2,1,'Число признаков на первом уровне сжатия.')}
        {field('vae_levels','Уровни сжатия VAE',1,1,'Каждый уровень делит ширину и высоту на два.')}
        {field('vae_depth','Блоки VAE на уровень',1,1,'Число блоков обработки на каждом масштабе VAE.')}
        {field('latent_channels','Каналы латента',1,1,'Сколько значений хранит каждая точка сжатого изображения.')}
      </div> : <small>Генератор работает непосредственно с пикселями RGB.</small>}
    </section>
  </>
}

export function Blueprint(props:Options) {
  const {p,patch,captioned}=props
  const scratch=p.mode==='scratch'
  const custom=scalable(p.architecture)
  if(!scratch && p.mode!=='condition')return null
  return <Panel title={scratch?'Архитектура':'Добавить управление текстом'} className="im-design">
    <div className="stack">
      {scratch && <div className="im-modes" role="group" aria-label="Архитектура генератора">
        {[
          {id:architectures.native,icon:Waves,label:'Учебный пример'},
          {id:architectures.unet,icon:Layers3,label:'Свёрточные блоки'},
          {id:architectures.dit,icon:Component,label:'Патчи и внимание'},
        ].map(({id,icon:Icon,label})=><button type="button" key={id}
          aria-pressed={p.architecture===id} data-design={id} onClick={()=>{
            if(p.architecture!==id)patch({...newArchitecture(id,captioned),prompt:p.prompt,device:p.device,
              precision:p.precision,seed:p.seed,threads:p.threads},'balanced')
          }}>
          <Icon/><strong>{architectureTitle(id)}</strong><small>{label}</small>
        </button>)}
      </div>}
      {scratch && !custom && <small>Forge Pixel связывает слова с цветом и формой. Для настраиваемых сеток, VAE и обучения без текста выберите U-Net или DiT.</small>}
      {scratch && custom && <VisualDesign {...props}/>}
      {custom && <TextDesign {...props}/>}
    </div>
  </Panel>
}

export function ComponentTraining({p,patch}:Options) {
  const transfer=p.mode==='condition'||p.mode==='finetune'
  if(!scalable(p.architecture)||p.mode==='lora')return null
  const hasText=p.text_encoder!=='none'
  const hasEncoder=hasText && p.text_encoder!=='hash'
  const updates=p.vae && !p.freeze_vae
  const rates=[
    {id:'text',name:'Темп энкодера',enabled:hasEncoder && !p.freeze_text},
    {id:'bridge',name:'Темп моста',enabled:hasText && !p.freeze_bridge},
    {id:'vae',name:'Темп VAE',enabled:updates},
  ].filter(x=>x.enabled)
  return <Panel title="Обучаемые компоненты" className="im-freeze">
    <div className="stack">
      {transfer && <>
        <Field label="Зрительная часть" hint={p.backbone_mode==='frozen' ?
          'Все веса генератора сохранятся. Энкодер, мост и VAE настраиваются отдельно.' :
          p.backbone_mode==='head' ? 'Частичное обучение обновляет только выходной блок генератора. Остальные зрительные слои сохраняют исходные веса.' :
          'Обновляются все слои генератора. Для градиентов и оптимизатора потребуется больше памяти.'}>
          <select value={p.backbone_mode} data-design="backbone" onChange={e=>patch({backbone_mode:e.target.value})}>
            <option value="frozen">Заморозить целиком</option>
            <option value="head">Обучать выходной блок</option>
            <option value="all">Обучать все слои</option>
          </select>
        </Field>
        <div className="row">
          {hasText && <Button onClick={()=>patch({backbone_mode:'frozen',freeze_text:true,freeze_vae:true,
            freeze_bridge:false,vae_steps:0})}>Только мост</Button>}
          <Button onClick={()=>patch({backbone_mode:'all',freeze_vae:false,freeze_text:false,freeze_bridge:false})}>
            Обучать вместе</Button>
        </div>
      </>}
      {hasEncoder && (transfer || p.text_encoder==='external') &&
        <Toggle checked={p.freeze_text} onChange={v=>patch({freeze_text:v})}
          hint="Энкодер читает подписи без изменения своих весов. Снимите флажок для его дообучения.">Заморозить текстовый энкодер</Toggle>}
      {hasText && p.mode==='finetune' &&
        <Toggle checked={p.freeze_bridge} onChange={v=>patch({freeze_bridge:v})}
          hint="Сохраните веса, связывающие текст со зрительными признаками.">Заморозить мост</Toggle>}
      {p.vae && transfer &&
        <Toggle checked={p.freeze_vae} onChange={v=>patch({freeze_vae:v,vae_steps:0})}
          hint="Сохраните способ сжатия и восстановления изображений. Отдельная фаза VAE отключится.">Заморозить VAE</Toggle>}
      {updates && <>
        <NumberField label="Первые шаги только для VAE" min={0} max={Math.max(0,p.steps-1)} value={p.vae_steps}
          hint="Ноль включает совместную оптимизацию. При другом значении VAE обучится первым и зафиксируется на оставшихся шагах."
          onChange={v=>patch({vae_steps:v})}/>
        <div className="grid2">
          <NumberField label="Вес реконструкции" value={p.vae_weight} step="any" min={.00000001} max={10000}
            hint="Насколько важна точность восстановления исходных пикселей." onChange={v=>patch({vae_weight:v})}/>
          <NumberField label="Вес KL" value={p.vae_kl} step="any" min={0} max={10000}
            hint="Насколько близким к стандартному нормальному распределению должен быть сжатый код. Ноль отключает это условие."
            onChange={v=>patch({vae_kl:v})}/>
        </div>
      </>}
      {!!rates.length && <>
        <div className="grid2">
          {rates.map(item=><NumberField key={item.id} label={item.name} value={p['lr_'+item.id]??p.lr}
            hint={p['lr_'+item.id]==null ? 'Следует общему темпу. Введите значение, чтобы задать отдельный стартовый темп.' :
              'Свой стартовый темп. Дальше действует общее расписание.'}
            step="any" min={1e-10} max={1} onChange={v=>patch({['lr_'+item.id]:v})}/>)}
        </div>
        <div className="split">
          <small>Сброс применяется ко всем компонентам.</small>
          <Button variant="ghost" onClick={()=>patch({lr_text:null,lr_bridge:null,lr_vae:null})}>Вернуть общий темп</Button>
        </div>
      </>}
      {transfer && <small>Будет создана новая версия с отдельным состоянием оптимизатора. Для замороженных весов программа проверит побайтное совпадение.</small>}
    </div>
  </Panel>
}

export function BlueprintSummary({p,plan}:{p:Dict,plan:Dict}) {
  if(!plan.components)return null
  const units=[
    {id:'text',label:'Энкодер',info:encoderName(p),icon:ScanText},
    {id:'bridge',label:'Мост',info:p.text_encoder==='none'?'Отключён':bridgeName(p),icon:Network},
    {id:'backbone',label:'Генератор',info:architectureTitle(p.architecture)+' · '+(p.objective==='flow'?'Flow Matching':'Диффузия'),icon:BrainCircuit},
    {id:'vae',label:'Декодер',info:p.vae?'VAE · '+plan.grid.join(' × '):'RGB',icon:Box},
    {id:'adapter',label:'Адаптер',info:'LoRA · r = '+p.rank,icon:Layers3},
  ]
  return <div className="im-assembly">
    <div className="split"><strong>Состав модели</strong><small>Обучаемые / все</small></div>
    <ol>{units.map(({id,label,info,icon:Icon})=>{
      const part=plan.components[id]
      if(!part)return null
      return <li key={id} className={part.trainable?'learns':''}>
        <Icon/><div><strong>{label}</strong><small>{info}</small></div>
        <span>{num(part.trainable)} / {num(part.total)}</span>
      </li>
    })}</ol>
    <div className="split"><span>Заморожено</span><strong>{num(plan.frozen)}</strong></div>
  </div>
}
