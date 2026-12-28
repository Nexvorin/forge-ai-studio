import { useEffect, useState } from 'react'
import { ArrowRight, CirclePlay, Clock3, FlaskConical, Gauge, PackagePlus, Play } from 'lucide-react'
import { active, api, bytes, duration, num, units, useQuery, useStudio, type Dict } from '../../studio'
import { Button, Empty, Field, JobProgress, Loading, Meter, Notice, NumberField, Panel, Readings, Reveal, Toggle } from '../../ui'
import { blocked, DeviceField, NumericOptions } from '../../modelTools'
import { Report, RunChart, RunSummary, useHistory } from '../../runs'
import { useLab } from './lab'
import { matchCache, Targets } from './Targets'

function Calculator(){
  const {study,stats,jobs}=useLab()
  const key=study!.id
  const budget=study!.params.budget
  const [input,set]=useState<Dict>({seconds:budget.seconds,epochs:1})
  const last=jobs[0]
  const result=useQuery<Dict>('distill_estimate',{study:key,...input},0,200)
  const reload=result.reload
  useEffect(()=>{if(last && !active(last))reload()},[last?.id,last?.status,stats.accepted,reload])
  const v=result.data
  return <Panel title="Время и ресурсы">
    <div className="stack">
      <div className="row">{[3,8,24,72].map(h=><Button key={h} variant={input.seconds===3600*h?'primary':'default'}
        onClick={()=>set({...input,seconds:h*3600})}>{h} ч</Button>)}</div>
      <details><summary>Условия расчёта</summary>
        <div className="stack">
          <NumericOptions values={{...input,inputs:input.inputs??v?.inputs,outputs:input.outputs??v?.outputs}}
            onChange={(key,n)=>set({...input,[key]:n})} fields={[
              ['seconds','Время, с',1,31536000],['epochs','Эпохи',.01,10000,undefined,.1],
              ['inputs','Вход, токены',1,131072,undefined,'any'],['outputs','Ответ, токены',1,32768,undefined,'any']]}/>
          <Button onClick={()=>set({seconds:budget.seconds,epochs:1})}>Вернуть измеренные значения</Button>
        </div>
      </details>
      {result.error && <Notice tone="error">{result.error}</Notice>}
      {result.loading && <Loading text="Рассчитываем время"/>}
      {v && <>
        <div className="ds-totals"><div><small>Расчётное время</small><strong>{duration(v.duration)}</strong></div>
          <div><small>За {duration(input.seconds)}</small><strong>{v.feasible==null?'Нет замера':num(v.feasible)+' зад.'}</strong></div></div>
        <Readings rows={[
          ['Ответы в пробе',num(v.samples.n)], ['Загрузка учителя',duration(v.load)], ['Обработка ввода',duration(v.prefill)],
          ['Вывод токенов',duration(v.decode)],['Генерация с повторами',duration(v.generation)],
          ['Повторных запросов',num(v.retries)],['Фильтры',duration(v.review)],['Модель-судья',duration(v.judge)],
          ['Выгрузка',duration(v.unload)],['Токенизация и подготовка',duration(v.prepare)],
          ['Обучение',duration(v.training)],['Сохранение',duration(v.save)],['Тестирование',duration(v.evaluation)],
          ['Объём ответов',bytes(v.dataset_bytes)],['Ученик и точки',bytes(v.student_disk)],
          ['Энергия видеокарты',units(v.kwh,'кВт·ч',4)],['По тарифу',units(v.price,'₽',2)]
        ]}/>
        {v.duration==null?<Notice>Для прогноза получите несколько реальных ответов. Затем измерьте обучение копии ученика.</Notice>:
          <p className="muted small">{v.partial?'Частичный прогноз. Пропущены этапы без замера. ':''}
            Учтены ограничения по времени и токенам. Подтверждение человеком не учитывается. Скорость зависит от длины и кэша.</p>}
        <details><summary>Объём кэша распределений</summary>
          <Readings rows={[[ 'Все логиты FP32',bytes(v.cache_full)],['Top-'+v.top_k+' и остаток',bytes(v.cache_topk)]]}/>
          <p className="muted small">Расчёт для целевых позиций. При обучении по тексту такой кэш не нужен.</p></details>
      </>}
    </div>
  </Panel>
}

export function Generate(){
  const {study,stats,usage,launch,current,jobs,busy,show}=useLab()
  const cfg=study!.params
  const [limit,setLimit]=useState(Math.min(3,cfg.count))
  const last=jobs.find(j=>j.kind==='distill_generate')
  const done=stats.tasks || 0
  const finished=done>=cfg.count
  const pending=cfg.count-done
  const query=useQuery<Dict>('distill_rows',{study:study!.id,status:'all',limit:4},current?2000:0)
  const reload=query.reload
  useEffect(()=>{reload()},[stats.total,reload])
  return <div className="ds-wide">
    <div className="stack">
      <Panel title="Партия ответов" actions={<span className="muted">{cfg.teachers.map((v:Dict)=>v.name).join(' · ')}</span>}>
        <div className="stack">
          <p>{cfg.goal}</p>
          <div className="ds-totals">
            <div><small>Готово заданий</small><strong>{num(done)} / {num(cfg.count)}</strong></div>
            <div><small>К проверке</small><strong>{num(stats.pending)}</strong></div>
            <div><small>Вариантов</small><strong>{num(cfg.variants)}</strong></div>
          </div>
          <Meter value={done/cfg.count} label="Готово заданий"/>
          {!finished && <div className="ds-inline">
            <NumberField label="Пробная партия" value={limit} min={1} max={Math.min(20,pending)}
              onChange={setLimit} hint="Эти примеры останутся в наборе."/>
            <Button icon={FlaskConical} busy={busy} disabled={!!current || limit<1 || limit>Math.min(20,pending)}
              onClick={()=>launch('distill_generate','Пробная генерация',{limit:Math.min(cfg.count,done+limit)})}>Получить примеры</Button>
          </div>}
          <div className="row">
            {!finished && <Button variant="primary" icon={Play} disabled={!!current} busy={busy}
              onClick={()=>launch('distill_generate','Генерация учебных примеров')}>{done?'Сгенерировать остальные':'Запустить генерацию'}</Button>}
            <Button variant={finished?'primary':'default'} disabled={!stats.total} onClick={()=>show('review')}>К проверке<ArrowRight/></Button>
          </div>
          {last && !active(last) && <JobProgress id={last.id}/>}
          {last?.result.reason && <Notice tone="warn">{last.result.reason}</Notice>}
        </div>
      </Panel>
      <Panel title="Использованный бюджет">
        <div className="stack">{[
          ['Запросы',usage.tokens + usage.reserved,cfg.budget.tokens,num(usage.tokens + usage.reserved)+' из '+num(cfg.budget.tokens)+' ток.'],
          ['Время',usage.seconds,cfg.budget.seconds,duration(usage.seconds)+' из '+duration(cfg.budget.seconds)],
          ['Данные',usage.bytes,cfg.budget.disk_gb * 2**30,bytes(usage.bytes)+' из '+bytes(cfg.budget.disk_gb * 2**30)]
        ].map(([label,n,max,value])=><div key={label} className="stack tight">
          <div className="split"><span>{label}</span><span className="secondary">{value}</span></div>
          <Meter label={label} value={n/max}/>
        </div>)}</div>
        {!!usage.reserved && <p className="muted small">Зарезервировано {num(usage.reserved)} токенов для запросов без подтверждения расхода.</p>}
      </Panel>
      {query.data?.items.length>0 && <Panel title="Первые ответы">
        {query.data?.items.map((r:Dict)=><article key={r.id} className="ds-example">
          <strong>{r.candidate.question || 'Нарушена структура'}</strong><p>{r.candidate.answer}</p>
          <small>{r.validation.reasons?.join(' · ') || units(r.validation.student_tokens,'ток. ученика')}</small>
        </article>)}
      </Panel>}
    </div>
    <Calculator/>
  </div>
}

export function Training(){
  const {state,go}=useStudio()
  const {study,jobs,stats,busy,task,reload,show,current,student}=useLab()
  const packs=jobs.filter(j=>j.kind==='distill_pack' && j.status==='completed' && j.result.datasets?.length)
  const [key,select]=useState('')
  const pack=packs.find(j=>j.id===key)||packs[0]
  const [base,setBase]=useState('')
  const [selection,setSelection]=useState<number[]>([])
  const [train,set]=useState<Dict>({mode:'sft',device:'cpu',threads:1,batch_size:1,accumulation:1,steps:20,lr:.0001,save_interval:10,
    precision:'fp32',eval_interval:10,keep:3,rank:8,alpha:16,max_epochs:0,objective:'standard',ce_weight:.5,dpo_beta:.1})
  const [options,configure]=useState<Dict>({temperature:2,k:32,
    teacher:study!.params.teachers.find((t:Dict)=>t.backend==='forge'&&t.weights)?.id||''})
  const [weights,setWeights]=useState<Dict>({})
  const cfg=study!.params
  const datasets:Dict[]=pack?.result.datasets||[]
  const trained=jobs.filter(j=>j.kind==='train' && j.result.item_id)
  const recent=jobs.find(j=>j.kind==='train')
  const calibration=jobs.find(j=>j.kind==='benchmark')
  const history=useHistory(recent)
  const chosen=datasets.filter(d=>!selection.length||selection.includes(d.stage))
  const n=chosen.reduce((s,d)=>s+d.count,0)
  const reason=blocked(train.device,state.hardware)
  const change=(k:string,v:unknown)=>set(t=>({...t,[k]:v}))
  const sources=chosen.map(d=>({id:d.id,weight:weights[d.id]??d.weight}))
  const controls={...options,device:train.device,threads:train.threads,method:train.objective}
  const initial=base||study!.snapshot
  const latestCache=jobs.find(j=>j.kind==='distill_cache' && j.status==='completed' &&
    matchCache(j.params,initial,sources,controls))
  const ready=latestCache?.result.verified && !latestCache.params.plan_only ? latestCache : undefined
  const missing=train.objective!=='standard'&&!ready
  const plan=useQuery<Dict>('estimate',student?{config:student.meta.config,train:{...train,sequence_length:cfg.context,whole_examples:true}}:null,0,230)
  const disabledReason = reason || plan.error || (current ? 'Дождитесь завершения текущей задачи программы.' :
    !n ? 'Выберите набор с проверенными примерами для обучения.' :
      missing ? 'Сначала создайте и проверьте кэш выбранного метода.' : '')
  const start=(kind:string)=>task(async()=>{
    await api(kind,{study:study!.id,base:initial,train,sources,cache_job:ready?.id})
    reload()
  })
  if(!pack)return <Empty icon={PackagePlus} title="Соберите версию данных" actions={<Button onClick={()=>show('review')}>К проверке</Button>}>
    Принято примеров · {num(stats.accepted)}. Во время сборки студия создаст отдельный снимок ученика.
  </Empty>
  return <div className="stack">
    {recent && <Panel title={recent.name} actions={<Button onClick={()=>go('train',recent.id)}>Открыть обучение<ArrowRight/></Button>}>
      <div className="stack">
        <RunSummary run={recent}/>{!!history.data?.metrics.length && <RunChart run={recent} rows={history.data.metrics}/>}
        <div className="row">
          <Report id={recent.id}/>
          {recent.result.item_id && <Button variant="primary" onClick={()=>show('compare')}>Сравнить ответы</Button>}
        </div>
      </div>
    </Panel>}
    <div className="ds-wide">
      <Panel title="Дообучение на ответах">
        <div className="stack">
          <div className="grid2">
            <Field label="Версия данных"><select value={pack.id} onChange={e=>{select(e.target.value);setSelection([])}}>
              {packs.map((j,i)=><option value={j.id} key={j.id}>Сборка {packs.length-i} · {num(j.result.count)} примеров</option>)}
            </select></Field>
            <Field label="Начальные веса"><select value={base} onChange={e=>setBase(e.target.value)}>
              <option value="">Копия исходного ученика</option>
              {trained.map((j,i)=><option key={j.id} value={j.result.item_id}>{j.name} · запуск {trained.length-i}</option>)}
            </select></Field>
          </div>
          <div className="split"><h3>Этапы и смешивание</h3>
            <Button variant="ghost" onClick={()=>setSelection([])}>Смешать все этапы</Button>
          </div>
          {datasets.map(d=><div className="ds-source" key={d.id}>
            <div><Toggle checked={!selection.length || selection.includes(d.stage)} onChange={yes=>{
              const old=selection.length?selection:datasets.map(r=>r.stage)
              const stages=yes?[...old,d.stage]:old.filter(i=>i!==d.stage)
              if(stages.length)setSelection(stages)
            }}>{cfg.plan[d.stage].topic} · {num(d.count)}</Toggle>
            <Button variant="ghost" onClick={()=>{
              setSelection([d.stage])
              const row=cfg.plan[d.stage]
              set({...train,lr:row.lr,steps:row.steps,max_epochs:row.repeats})
            }}>Только этот этап и его настройки</Button></div>
            <NumberField label="Вес" value={weights[d.id]??d.weight} min={.00001} step="any"
              onChange={w=>setWeights({...weights,[d.id]:w})}/>
          </div>)}
          <div className="grid2">
            <Field label="Метод обучения"><select value={train.mode} onChange={e=>change('mode',e.target.value)}>
              <option value="sft">SFT · полные веса</option><option value="lora_sft">LoRA · только адаптер</option>
            </select></Field>
            <DeviceField value={train.device} onChange={device=>set({...train,device,precision:device==='cpu'?'fp32':'bf16'})}/>
          </div>
          <Targets controls={controls} settings={train} set={set} change={(k,v)=>{
            if(k==='objective')change(k,v)
            else configure({...options,[k]:v})
          }} sources={sources} base={initial} ready={ready}/>
          <NumericOptions cols={3} values={train} onChange={change} fields={[
            ['steps','Шаги',1,1e7],['lr','Скорость обучения',1e-8,1,undefined,'any'],['batch_size','Батч',1,65536],
            ['save_interval','Интервал точек',1,1e7],['max_epochs','Лимит эпох',0,1000,'0 ограничивает по шагам','any'],
            ['accumulation','Накопление',1,65536]]}/>
          {train.mode==='lora_sft' && <NumericOptions values={train} onChange={change} fields={[
            ['rank','Ранг',1,1024],['alpha','Альфа',.01,1024,undefined,'any']]}/>}
          {train.device!=='cpu' && <Field label="Точность"><select value={train.precision} onChange={e=>change('precision',e.target.value)}>
            <option value="bf16">BF16</option><option value="fp16">FP16</option><option value="fp32">FP32</option></select></Field>}
          {plan.error && <Notice tone="error">{plan.error}</Notice>}
          {reason && <Notice tone="warn">{reason}</Notice>}
          <div className="row"><Button icon={Gauge} disabled={missing || !!current || !!reason || !!plan.error} busy={busy}
              onClick={()=>start('distill_benchmark')}>Измерить скорость</Button>
              <Button icon={Play} variant="primary" disabled={!!disabledReason} busy={busy} title={disabledReason}
              onClick={()=>start('distill_train')}>Обучить копию</Button></div>
            {disabledReason && !reason && !plan.error && <small>{disabledReason}</small>}
        </div>
      </Panel>
      <div className="stack">
        <Panel title="Ученик">
          <Readings rows={[[ 'Модель',student?.name],['Примеры',num(n)],['Контекст',num(cfg.context)],
            ['Обучаемые параметры',num(plan.data?.trainable)],['Оценка RAM',bytes(plan.data?.ram_bytes)],
            ['Оценка VRAM',bytes(plan.data?.vram_bytes)],['Место на диске',bytes(plan.data?.disk_bytes)]]}/>
          <p className="muted small ds-section">Обучение учитывает ответы и EOS. Остальные токены служат контекстом. При смене параметров повторите замер.</p>
        </Panel>
        {calibration && <Panel title="Последний замер">
          <JobProgress id={calibration.id}/>
          <Readings rows={[[ 'Скорость',units(calibration.result.tps,'ток/с')],['Шаг',units(calibration.result.step_ms,'мс',2)],
            ['Батч',num(calibration.result.batch_size)]]}/>
        </Panel>}
        <Panel title="Чаты ученика"><div className="stack">
          <Button onClick={()=>go('chat',pack.result.base)}>До обучения</Button>
          {trained[0] && <Button onClick={()=>go('chat',trained[0].result.item_id)}>После обучения</Button>}
          <Button onClick={()=>show('diagnose')}>Проверить навыки</Button>
        </div></Panel>
      </div>
    </div>
  </div>
}
