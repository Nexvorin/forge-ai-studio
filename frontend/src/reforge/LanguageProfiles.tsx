import { useState, type ReactNode } from 'react'
import { Check, CircuitBoard, Gauge, Layers3, RotateCw, Sparkles } from 'lucide-react'
import { bytes, duration, num, useQuery, useStudio, type Dict } from '../studio'
import { Button, Loading, Notice, Readings } from '../ui'
import { blocked } from '../modelTools'
import { cautions } from '../ResourcePlan'
import './guided.css'

type Targets = {
  profile:string, preset:string, vocab_size:number, seconds:number, plan:Dict, reduced:boolean, effective_batch:number
}
type Props = {
  device:string, mode:string, vocab?:number, limits?:Dict,
  action:(profile:Targets,disabled:boolean)=>ReactNode
}

const choices = [
  {id:'quick',icon:Gauge,title:'Быстрый эксперимент',hint:'Проверьте, как проходит обучение, на маленькой сети.'},
  {id:'memory',icon:CircuitBoard,title:'Экономия памяти',hint:'Один пример за раз, накопление градиентов и пересчёт активаций.'},
  {id:'balanced',icon:Layers3,title:'Сбалансированный',hint:'Увеличьте словарь и число шагов на своих данных.'},
  {id:'quality',icon:Sparkles,title:'Высокое качество',hint:'Больше параметров и времени. Понадобится больше примеров.'},
]

export function LanguageProfiles({device,mode,vocab,limits,action}:Props){
  const [profile,choose] = useState('quick')
  const {state} = useStudio()
  const reason=blocked(device,state.hardware)
  const {data,error,loading,reload} = useQuery<Targets>('language_profile',
    reason?null:{profile,device,mode,vocab_size:vocab,limits},0,80)
  const plan=data?.plan, train=plan?.train
  const warnings=plan?cautions(plan,state.hardware,{...state.settings,...limits},state.root):[]
  return <section className="stack guide-profiles" aria-label="Подбор настроек">
    <div className="guide-grid">
      {choices.map(({id,title,hint,icon:Icon})=><button type="button" key={id} data-profile={id}
        aria-pressed={profile===id} onClick={()=>choose(id)}>
        <Icon/><strong>{title}</strong>{profile===id&&<Check/>}<small>{hint}</small>
      </button>)}
    </div>
    {loading && <Loading text="Оцениваем размер модели и память"/>}
    {(error || reason) && <Notice tone="warn">{reason || error} <Button icon={RotateCw} variant="ghost" onClick={reload}>Пересчитать</Button></Notice>}
    {data && plan && <>
      {data.reduced && <Notice>Размер сети уменьшен с учётом доступных ресурсов.</Notice>}
      <div className="grid2 guide-stats">
        <Readings rows={[
          ['Параметры модели',num(plan.parameters)],['Слои · ширина',num(plan.config.layers)+' × '+num(plan.config.width)],
          ['Словарь · контекст',num(data.vocab_size)+' · '+num(plan.sequence_length)],
          ['Шаги · лимит времени',num(train.steps)+' · '+duration(data.seconds)],
        ]}/>
        <Readings rows={[
          ['RAM тензоров',bytes(plan.ram_bytes)],
          [train.device==='cpu'?'Потоки CPU':'VRAM',train.device==='cpu'?num(train.threads):bytes(plan.vram_bytes)],
          ['Контрольные точки',bytes(plan.disk_bytes)],
          ['Точность · батч',train.precision.toUpperCase()+' · '+train.batch_size+' × '+train.accumulation],
        ]}/>
      </div>
      <small>Батч задаёт, сколько примеров обрабатывается одновременно. Больший батч требует больше памяти. За шаг накопится градиент по {num(data.effective_batch)} примерам.</small>
      <small>Оценка не учитывает все расходы процесса. Фактический словарь может быть меньше. Перед запуском ресурсы проверяются повторно.</small>
      {warnings.map(w=><Notice tone="warn" key={w}>{w}</Notice>)}
      <div className="row">
        {action(data,!!warnings.length || !!reason)}
        <Button icon={RotateCw} variant="ghost" onClick={reload}>Пересчитать</Button>
      </div>
    </>}
  </section>
}
