import { useState, type PointerEvent } from 'react'
import { ChevronLeft, ChevronRight, Dices, Download, FileImage, Image as Picture, RotateCw, SlidersHorizontal, Sparkles } from 'lucide-react'
import { byKind, dateTime, num, useQuery, useStudio, type Dict, type Item } from '../studio'
import { Button, Empty, Field, Notice, NumberField, Panel, Readings, Reveal } from '../ui'
import { DeviceField, ModelActions, OpenModel, Thumbnail, VersionField } from './Common'
import { architectures, architectureTitle, attachModel, scalable, type Catalog, type Context } from './flow'
import SourceEditor from './Mask'

function Comparison({item}:{item:Item}) {
  const {state}=useStudio()
  const hasInput = item.meta.mode!=='text'
  const [compare,select]=useState(hasInput?'input':'')
  const [cut,slide] = useState(42)
  const {width,height} = item.meta
  const versions=byKind(state.items,'imaging_result').filter(v=>v.id!==item.id &&
    width===v.meta.width && height===v.meta.height)
  const other=versions.find(v=>v.id===compare)
  const source=compare==='input' && hasInput
  const comparing=source || !!other
  const left=source?'До изменения':'Для сравнения'
  const right=source?'После изменения':'Результат'
  const move=(event:PointerEvent<HTMLDivElement>)=>{
    if(!comparing||!event.currentTarget.hasPointerCapture(event.pointerId))return
    const box=event.currentTarget.getBoundingClientRect()
    slide(Math.min(100,Math.max(0,Math.round((event.clientX-box.left)*100/box.width))))
  }
  return <div className="im-compare stack tight">
    {!!versions.length && <Field label="Сравнить с" hint="В списке доступны результаты с той же шириной и высотой.">
      <select value={comparing?compare:''} className="im-compare-pick" onChange={event=>{
        select(event.target.value)
        slide(50)
      }}>
        <option value="">Только результат</option>
        {hasInput && <option value="input">Исходное изображение</option>}
        <optgroup label="Результаты того же размера">
          {versions.map(v=><option key={v.id} value={v.id}>{v.name} · Seed {v.meta.seed} · {dateTime(v.created)} · {v.id.slice(0,6)}</option>)}
        </optgroup>
      </select>
    </Field>}
    <div className={'im-picture'+(comparing?' comparing':'')} style={{aspectRatio:width+'/'+height,width:'min(100%,'+(530*width/height)+'px)'}}
      onPointerDown={e=>{
        if(!comparing||e.button!==0||!e.isPrimary)return
        e.preventDefault()
        e.currentTarget.setPointerCapture(e.pointerId)
        move(e)
      }} onPointerMove={move} onPointerUp={move}>
      <Thumbnail id={item.id} size={1024} label="Результат генерации"/>
      {comparing && <>
        <div className="im-before" style={{clipPath:'inset(0 '+(100-cut)+'% 0 0)'}}>
          <Thumbnail id={other?.id||item.id} size={1024} part={other?'result':'input'} label={other?'Для сравнения':'Исходник'}/>
        </div>
        {cut>0 && cut<100 && <i style={{left:cut+'%'}}/>}
      </>}
    </div>
    {comparing && <div className="im-compare-slider">
      <Button variant="ghost" aria-pressed={cut===100} onClick={()=>slide(100)}>{left}</Button>
      <input type="range" aria-label="Сравнить до и после" value={cut} min={0} max={100}
        aria-valuetext={left+' '+num(cut)+'%, '+right+' '+num(100-cut)+'%'}
        onChange={e=>slide(e.target.valueAsNumber)}/>
      <Button variant="ghost" aria-pressed={cut===0} onClick={()=>slide(0)}>{right}</Button>
    </div>}
    {comparing && <small>Перетащите границу на изображении или выберите сторону целиком.</small>}
  </div>
}

function ResultActions({ctx,item}:{ctx:Context,item:Item}) {
  const {ws,set,run,busy}=ctx
  const recipe=useQuery<Dict>('imaging_recipe',{id:item.id})
  const p = recipe.data
  return <>
    <Comparison key={item.id} item={item}/>
    <div className="split"><strong>{num(item.meta.width)} × {num(item.meta.height)}</strong>
      <div className="row"><span className="muted">{dateTime(item.created)}</span><Reveal path={item.path}/></div>
    </div>
    {recipe.error && <Notice tone="error">{recipe.error}</Notice>}
    {p && <details className="im-recipe">
      <summary>Параметры результата · Seed {p.seed}</summary>
      <Readings rows={[
        ['Описание',p.prompt || '—'], ['Исключить',p.negative || '—'], ['Шаги',num(p.steps)],
        ['Алгоритм',p.algorithm==='ddim'?'DDIM':p.algorithm==='euler'?'Euler':p.algorithm==='heun'?'Heun':'DDIM η = 1'],
        ['Сила подсказки',p.prompt ? num(p.guidance,2) : '—'],['Сила LoRA',p.adapter ? num(p.adapter_scale,2) : '—'],
      ]}/>
      <div className="row im-hint">
        <Button icon={SlidersHorizontal} disabled={busy} onClick={()=>set({options:p})}>Вернуть параметры</Button>
        <Button icon={RotateCw} disabled={busy} onClick={()=>run('generate',p,item.name)}>Повторить точно</Button>
      </div>
    </details>}
    <div className="row">
      <Button icon={Download} data-learn="imaging-export" disabled={busy}
        onClick={()=>run('export',{item:item.id},item.name)}>Экспорт PNG и настроек</Button>
      <Button icon={Picture} disabled={busy} onClick={()=>set({options:{...ws.options,
        source:{item:item.id},mode:'image',width:item.meta.width,height:item.meta.height,mask:[]}})}>
        Взять за основу</Button>
    </div>
  </>
}

function Gallery({ctx,model}:{ctx:Context,model?:Item}) {
  const {state} = useStudio()
  const {ws,set}=ctx
  const [page,show] = useState(0)
  const pageSize=6
  const all=byKind(state.items,'imaging_result')
  const selected=all.find(r=>r.id===ws.result)
  const shown=all.slice(page*pageSize,page*pageSize+pageSize)
  const count=Math.ceil(all.length/pageSize)
  return <div className="stack im-results">
    <Panel title={selected?'Готовое изображение':'Результат'} className="im-result">
      <div className="stack">
        {selected ? <ResultActions ctx={ctx} item={selected}/> :
          model?.meta.cover ? <figure className="im-last-sample">
            <Thumbnail id={model.id} size={512} label="Образец после обучения"/>
            <figcaption>Предпросмотр из обучения. Создайте изображение со своими параметрами.</figcaption>
          </figure> :
          <Empty icon={FileImage} title="Здесь появится изображение">Параметры сохранятся вместе с результатом в локальной галерее.</Empty>}
      </div>
    </Panel>
    {!!all.length && <Panel title="Галерея результатов" actions={count>1 ? <>
      <Button icon={ChevronLeft} title="Назад" disabled={page<=0} onClick={()=>show(page-1)}/>
      <span>{num(page+1)} / {num(count)}</span>
      <Button icon={ChevronRight} title="Вперёд" disabled={page>=count-1} onClick={()=>show(page+1)}/>
    </>:undefined}>
      <div className="im-grid">
        {shown.map(item=><button type="button" key={item.id} aria-pressed={selected?.id===item.id}
          onClick={()=>set({result:item.id})} title={item.name+' · '+dateTime(item.created)}>
          <Thumbnail id={item.id} size={256}/><span>Seed {String(item.meta.seed)}</span>
        </button>)}
      </div>
    </Panel>}
  </div>
}

export default function Generate({ctx,adapt}:{ctx:Context,adapt:(item:Item,mode?:string)=>void}) {
  const { state } = useStudio()
  const {ws,set,run,busy} = ctx
  const {items}=state
  const p=ws.options
  const model=items.find(m=>m.id===p.model && m.kind==='imaging_model')
  const adapter=items.find(m=>m.id===p.adapter && m.kind==='imaging_model')
  const current=adapter || model
  const ddpm=model?.meta.architecture===architectures.ddpm
  const design=model?.meta.config
  const custom=scalable(model?.meta.architecture)
  const flow=design?.objective==='flow'
  const noText=ddpm || design?.text_encoder==='none'
  const wordHash=design?.architecture===architectures.native || design?.text_encoder==='hash'
  const compatible=byKind(items,'imaging_model').filter(m=>m.meta.adapter && m.meta.base_hash===model?.meta.sha256)
  const catalog=useQuery<Catalog>('imaging_dataset',current?.meta.dataset ? {id:current.meta.dataset}:null)
  const suggestions=[...new Set(catalog.data?.rows.map(r=>r.caption || r.tags.join(' ')).filter(Boolean))].slice(0,6)
  const patch=(delta:Dict)=>set({options:{...p,...delta}})
  const validSize=[p.width,p.height].every(side=>Number.isInteger(side) && side>=8 && side<=16384 &&
    (custom || side%8===0)) && p.width*p.height<=24000000
  const validSteps=Number.isInteger(p.steps) && p.steps>=1 && p.steps<=1000
  const validSeed=Number.isInteger(p.seed) && p.seed>=0 && p.seed<2**32
  const gpu=state.hardware.gpus.find(g=>p.device==='cuda:'+g.index)
  const unavailable=p.device!=='cpu' && (!gpu || gpu.blocked || gpu.training_blocked)
  const canRun=model && validSize && validSteps && validSeed && !unavailable && (noText || p.prompt.trim()) && (p.mode==='text' || p.source &&
    (p.mode!=='inpaint' || p.mask.some((s:Dict)=>!s.erase)))
  const negativeHint=p.guidance===0 ? 'При нуле модель ориентируется только на это поле. Чтобы подавлять признаки, поднимите силу выше 1.' :
    p.guidance===1 ? 'При силе 1 это поле не влияет на результат. Для подавления признаков выберите значение выше 1.' :
    p.guidance<1 ? 'При силе ниже 1 оба описания смешиваются. Чтобы подавлять признаки, поднимите силу выше 1.' :
      'Укажите нежелательные признаки словами из подписей. При силе выше 1 модель старается ослабить их, но не гарантирует исключение.'
  function selectModel(id:string) {
    const m=items.find(m=>m.id===id)
    if(m)set({options:attachModel(m,p),result:''})
  }
  return <div className="im-render">
    <section className="panel stack im-prompt">
      <div className="split"><h2>Параметры генерации</h2><OpenModel run={run} busy={busy}/></div>
      <VersionField label="Модель" options={byKind(items,'imaging_model').filter(m=>!m.meta.adapter)} value={p.model}
        hint={model?undefined:'Сначала обучите генератор или подключите совместимые веса из локальной папки.'}
        onChange={selectModel}/>
      {model && <div className="im-model-info">
        <span>{architectureTitle(model.meta.architecture)} · {model.meta.config.width} × {model.meta.config.height}</span>
        <span>{num(model.meta.parameters)} { 'параметров' }</span>
      </div>}
      {custom && <small>{flow?'Flow Matching':'Диффузия'} · {design.vae?'VAE':'RGB'}
        {design.encoder?.name ? ' · '+design.encoder.name:''}</small>}
      {compatible.length>0 && <>
        <VersionField label="Адаптер LoRA" options={compatible} value={p.adapter||''}
          hint="Показаны только адаптеры, обученные на этих весах. Отключите адаптер для сравнения с основой."
          optional="Без адаптера" onChange={id=>patch({adapter:id||null})}/>
        {adapter && <Field label={'Сила LoRA · '+num(p.adapter_scale,2)} hint="Ноль отключает влияние адаптера. Единица соответствует обученной поправке.">
          <input data-learn="imaging-strength" type="range" min={0} max={2} step={.05} value={p.adapter_scale} onChange={e=>{
            patch({adapter_scale:e.target.valueAsNumber})
            window.dispatchEvent(new CustomEvent('forge-learn',{detail:'imaging-strength-changed'}))
          }}/>
        </Field>}
      </>}
      <div className="im-modes" role="group" aria-label="Тип генерации">
        {['text','image','inpaint'].map((id,i)=><button type="button" key={id}
          aria-pressed={p.mode===id} onClick={()=>patch({mode:id})}>
          {[noText?'Из шума':'По тексту','По снимку','По маске'][i]}
        </button>)}
      </div>
      {noText ? <>
        <Notice>Эта модель создаёт изображения без описания. Начните с шума или выберите исходное изображение.</Notice>
        {custom && model && !adapter && <Button data-design="attach-text" disabled={busy}
          onClick={()=>adapt(model,'condition')}>Добавить управление текстом</Button>}
      </> :
        <>
          <Field label="Описание" hint={wordHash ?
            'Используйте слова из подписей и тегов. Эта модель не учитывает порядок и повторы слов.' :
            'Начните со слов и порядка слов из подписей. Незнакомые сочетания могут получаться хуже.'}>
            <textarea maxLength={512} rows={2} placeholder="Что нужно нарисовать?" value={p.prompt}
              onChange={e=>patch({prompt:e.target.value})}/>
          </Field>
          {!!suggestions.length && <div className="row">
            {suggestions.map(value=><button type="button" className="im-token" key={value}
              onClick={()=>patch({prompt:value.slice(0,512)})}>{value}</button>)}
          </div>}
          <Field label="Исключить из изображения" hint={negativeHint}>
            <input data-design="negative" maxLength={512} value={p.negative} placeholder="Необязательно" onChange={e=>patch({negative:e.target.value})}/>
          </Field>
          <Field label={'Сила подсказки · '+num(p.guidance,2)}
            hint="При 1 используется только основное описание. Слишком высокие значения могут исказить цвета и контуры.">
            <input data-design="guidance" type="range" min={0} max={8} step={.05} value={p.guidance}
              aria-valuetext={num(p.guidance,2)} onChange={e=>patch({guidance:e.target.valueAsNumber})}/>
          </Field>
        </>}
      {p.mode!=='text' && <SourceEditor options={p} patch={patch}/>}
      <div className="grid2">
        <div className="im-seed">
          <NumberField label="Seed" hint="Задаёт шум. Для сравнения сохраните это число." min={0} max={2**32-1} value={p.seed} onChange={seed=>patch({seed})}/>
          <Button icon={Dices} title="Случайное начальное число" onClick={()=>patch({seed:crypto.getRandomValues(new Uint32Array(1))[0]})}/>
        </div>
        <NumberField label="Шаги генерации" min={1} max={1000} value={p.steps} onChange={steps=>patch({steps})}
          hint="На каждом шаге модель уточняет результат. Больше шагов требует больше времени."/>
        <NumberField label="Ширина PNG" min={8} max={16384} step={custom?1:8} value={p.width} onChange={width=>patch({width})}
          hint="Ширина файла в пикселях. Увеличение файла не добавляет деталей."/>
        <NumberField label="Высота PNG" min={8} max={16384} step={custom?1:8} value={p.height} onChange={height=>patch({height})}
          hint="Сохраните пропорции сетки, чтобы изображение не растянулось."/>
        <Field label="Алгоритм" hint={flow ?
          'Метод Эйлера вычисляет скорость один раз за шаг. Метод Хойна уточняет её второй оценкой и требует больше времени.' :
          'DDIM использует исходный шум. Вариант η = 1 добавляет шум и на промежуточных шагах. Для повторения оставьте прежний Seed.'}>
          <select value={p.algorithm} onChange={e=>patch({algorithm:e.target.value})}>
            {flow ? <><option value="euler">Euler</option><option value="heun">Heun</option></> :
              <><option value="ddim">DDIM</option><option value="ancestral">DDIM η = 1</option></>}
          </select>
        </Field>
        <DeviceField value={p.device} choose={device=>patch({device})}/>
      </div>
      {!validSize && <Notice tone="warn">Выберите от 8 до 16 384 пикселей по стороне и до 24 Мп в сумме.</Notice>}
      {!validSteps && <Notice tone="warn">Укажите целое число шагов от 1 до 1 000.</Notice>}
      {!validSeed && <Notice tone="warn">Укажите целое число Seed от 0 до 4 294 967 295.</Notice>}
      <small>{custom?'До 24 Мп и 32 МиБ на PNG.':'Обе стороны PNG должны быть кратны восьми. До 24 Мп и 32 МиБ на файл.'}</small>
      <Button variant="primary" data-learn="imaging-generate" icon={Sparkles} disabled={!canRun || busy || !ws.name.trim()}
        onClick={()=>run('generate',p)}>Создать изображение</Button>
      {current && model && <ModelActions ctx={ctx} model={current} onAdapt={()=>adapt(model)}/>}
    </section>
    <Gallery ctx={ctx} model={current}/>
  </div>
}
