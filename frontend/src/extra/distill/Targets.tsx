import { useState } from 'react'
import { Check, Database, Scale, Undo2 } from 'lucide-react'
import { api, bytes, num, units, useQuery, useStudio, type Dict } from '../../studio'
import { Button, Field, Notice, NumberField, Readings } from '../../ui'
import { useLab } from './lab'

export function Preferences({item}:{item:Dict}){
  const {study,current,task,busy,stats}=useLab()
  const {toast}=useStudio()
  const [other,pick]=useState('')
  const key=study!.id
  const params={study:key,slot:item.slot}
  const rows=useQuery<Dict>('distill_rows',{...params,status:'all',limit:100,query:''})
  const pairs=useQuery<Dict>('distill_preferences',params)
  const options:Dict[]=rows.data?.items||[]
  const chosen=options.find(v=>v.status==='accepted')
  const alternatives=options.filter(v=>v.status==='rejected' && v.candidate.messages?.length)
  const rejected=alternatives.find(v=>v.id===other)||alternatives[0]
  const pair=pairs.data?.items.find((v:Dict)=>v.chosen===chosen?.id&&v.rejected===rejected?.id)
  const name=(c:Dict)=>'Вариант '+(c.variant+1)+' · версия '+(c.revision+1)
  const choose=()=>task(async()=>{
    if(!chosen||!rejected)return
    await api('distill_preference',pair?{study:key,revoke:pair.id}:
      {study:key,confirmed:true,chosen:chosen.id,rejected:rejected.id,updated:[chosen.updated,rejected.updated]})
    toast(pair?'Выбор отозван':'Пара подтверждена для DPO')
    pairs.reload()
  })
  if(study!.params.variants===1 && options.length<2)return null
  return <details className="fold">
    <summary>Предпочтения DPO · {num(pairs.data?.total||0)} пар в программе</summary>
    <div className="stack">
      {(rows.error||pairs.error)&&<Notice tone="error">{rows.error||pairs.error}</Notice>}
      {chosen&&rejected?<><p className="secondary">Сравните два ответа на один диалог. Подтверждённая пара научит модель предпочитать первый вариант второму.</p>
        {alternatives.length>1 && <Field label="Отклонённый ответ"><select value={rejected.id} onChange={e=>pick(e.target.value)}>
          {alternatives.map(c=><option key={c.id} value={c.id}>{name(c)}</option>)}
        </select></Field>}
        <div className="grid2">
          <div><h3 className="positive">Принят</h3><small>{name(chosen)}</small><p className="ds-quote">{chosen.candidate.answer}</p></div>
          <div><h3>Отклонён</h3><small>{name(rejected)}</small><p className="ds-quote">{rejected.candidate.answer}</p></div>
        </div>
        <div><Button icon={pair?Undo2:Check} disabled={!!current} busy={busy} onClick={choose}>
          {pair?'Отозвать предпочтение':'Подтвердить эту пару для DPO'}</Button></div>
      </>:<p className="secondary">Примите лучший вариант и отклоните другой вручную. Затем выберите «Все» и подтвердите пару. Сейчас принято во всей программе · {num(stats.accepted)}.</p>}
    </div>
  </details>
}

export function matchCache(p:Dict,base:string,sources:Dict[],controls:Dict){
  if(p.base!==base || p.method!==controls.method || p.sources?.length!==sources.length ||
    !sources.every((v,i)=>p.sources[i].id===v.id && p.sources[i].weight===v.weight))return false
  if(p.options?.device!==controls.device)return false
  if(controls.method==='dpo')return true
  return p.teacher===controls.teacher&&p.options?.temperature===controls.temperature&&
    (controls.method!=='topk'||p.options?.k===controls.k)
}

type TargetProps={controls:Dict, change:(k:string,v:unknown)=>void, settings:Dict,
  set:(v:Dict)=>void, sources:Dict[], base:string, ready?:Dict}
export function Targets({controls:c,change,settings:t,set,sources,base,ready}:TargetProps){
  const {study,jobs,current,launch,busy,show}=useLab()
  const teachers:Dict[]=study!.params.teachers.filter((v:Dict)=>v.backend==='forge' && v.weights)
  const mode=c.method
  const dpo=mode==='dpo'
  const pairs=useQuery<Dict>('distill_preferences',dpo?{study:study!.id}:null)
  const plan=jobs.find(j=>j.kind==='distill_cache' && j.params.plan_only && j.status==='completed' &&
    matchCache(j.params,base,sources,c))
  const result=ready?.result || plan?.result
  const teacher=teachers.find(v=>v.id===c.teacher)
  const incompatible=!dpo && (teacher?.info.tokenizer_hash!==study!.params.tokenizer_hash || !teacher)
  const disabled=!!current||!sources.length||incompatible||dpo&&!pairs.data?.total
  const option=(k:string,v:unknown)=>set({...t,[k]:v})
  return <div className="stack">
    <Field label="Цель обучения">
      <select value={mode} onChange={e=>change('objective',e.target.value)}>
        <option value="standard">Текст ответов · обычная перекрёстная энтропия</option>
        <option value="logits">Полное распределение · CE и KL</option>
        <option value="topk">Top-K и остаточная масса · CE и KL</option>
        <option value="dpo">Подтверждённые предпочтения · DPO</option>
      </select>
    </Field>
    {mode!=='standard' && <>
      {dpo ? <>
        <div className="split"><h3>Подтверждено пар · {num(pairs.data?.total||0)}</h3>
          <Button icon={Scale} onClick={()=>show('review')}>К парам</Button></div>
        <p className="secondary">Для каждого общего диалога кэш хранит оценки двух ответов исходным учеником. Обе ветви должны помещаться в контекст.</p>
        <NumberField label="Коэффициент β" min={.000001} max={100} step="any" value={t.dpo_beta}
          onChange={v=>option('dpo_beta',v)} hint="Чувствительность DPO к изменению разницы логарифмов вероятностей."/>
      </> : <>
        <Field label="Учитель с доступными весами">
          <select disabled={!teachers.length} value={c.teacher} onChange={e=>change('teacher',e.target.value)}>
            {!teachers.length && <option value="">Нет подходящего профиля</option>}
            {teachers.map(x=><option value={x.id} key={x.id}>{x.name}</option>)}
          </select>
        </Field>
        {incompatible?<Notice tone="warn">Нужны веса Forge с одинаковыми словарями и специальными токенами. Для GGUF, серверов и разных словарей выберите обучение по тексту.</Notice>:<>
          <div className="grid2">
            <NumberField label="Температура T" min={.01} max={100} step="any" value={c.temperature}
              onChange={v=>change('temperature',v)} hint="Одинаковое сглаживание обоих распределений."/>
            <NumberField label="Вес CE · α" min={0} max={1} step="any" value={t.ce_weight}
              onChange={v=>option('ce_weight',v)} hint="Остальной вес умножается на T² и KL."/>
          </div>
          {mode==='topk' && <>
            <NumberField label="Число токенов K" min={1} max={1048576} value={c.k} onChange={v=>change('k',v)}/>
            <div className="row">{[8,16,32,64,128].map(k=><Button variant={k===c.k?'primary':'default'}
              onClick={()=>change('k',k)} key={k}>{k}</Button>)}</div>
            <p className="secondary small">Остальные токены объединяются в одну группу. Различия внутри неё в KL не учитываются.</p>
          </>}
        </>}
      </>}
      {result && <Readings rows={[
        ['Целые примеры',num(result.documents)],['Не уместились',num(result.excluded)],
        ['Позиции ответов',num(result.supervised_tokens)],['Кэш с запасом',bytes(result.cache_bytes)],
        ['Оценка пика RAM',bytes(result.peak_ram_bytes)],['Оценка пика VRAM',bytes(result.peak_vram_bytes)],
        ...(result.tail_mass!=null?[[ 'Средняя масса хвоста',units(result.tail_mass*100,'%',2)] as [string,string]]:[])]}/>}
      {result?.reason&&<Notice tone="warn">{result.reason}</Notice>}
      {ready && <Notice tone="ok">Кэш проверен при создании. Если изменили пары или очистили кэш, рассчитайте его заново.</Notice>}
      <div className="row">
        <Button disabled={disabled} busy={busy} onClick={()=>launch('distill_cache','Проверка совместимости и места',{...c,base,sources})}>
          {ready?'Рассчитать заново':'Рассчитать кэш'}</Button>
        {!ready && plan?.result.compatible && <Button icon={Database} disabled={disabled} busy={busy}
          onClick={()=>launch('distill_cache','Подготовка целей',{plan_id:plan.id,confirmed:true})}>Сохранить кэш · {bytes(plan.result.cache_bytes)}</Button>}
      </div>
    </>}
  </div>
}
