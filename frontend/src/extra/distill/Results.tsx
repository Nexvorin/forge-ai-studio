import { useEffect, useState } from 'react'
import { ArrowRight, Eye, GitBranch, MessageCircle, Play, Trophy } from 'lucide-react'
import { active, api, bytes, dateTime, duration, num, units, useStudio, type Dict, type Job } from '../../studio'
import { Button, CopyButton, Empty, Field, JobProgress, Notice, NumberField, Panel, Readings, Status, Toggle } from '../../ui'
import Distributions from '../../Distributions'
import RichText from '../../RichText'
import { Report } from '../../runs'
import { useLab } from './lab'

function Selector({items,value,change}:{items:Job[],value:string,change:(v:string)=>void}){
  return <Field label="Версия после обучения"><select value={value} onChange={e=>change(e.target.value)}>
    {items.map((j,i)=><option key={j.id} value={j.result.item_id}>Запуск {items.length-i} · шаг {j.result.step} · {dateTime(j.created)}</option>)}
  </select></Field>
}

function Comparison({job}:{job:Job}){
  const {study,task,busy}=useLab()
  const [shown,reveal]=useState(!job.params.blind||!!job.result.winner)
  const best=job.result.winner
  const {go,state,refresh}=useStudio()
  const names:Dict={teacher:'Учитель',before:'До обучения',after:'После обучения'}
  return <div className="stack">
    <div className="split">
      <h3>{job.result.prompt}</h3>
      {!shown && <Button icon={Eye} onClick={()=>reveal(true)}>Показать модели</Button>}
    </div>
    <div className="grid3">
      {job.result.answers.map((a:Dict,i:number)=><Panel key={a.id} title={shown?names[a.role]:'Ответ '+String.fromCharCode(65+i)}
          actions={<CopyButton text={a.text}/>}>
        <div className="stack">
          {shown && <small>{a.role==='teacher'?study!.params.teachers[0].name:state.items.find(r=>r.id===a.model)?.name}</small>}
          <div className="ds-answer">{a.text?<RichText text={a.text}/>:<span className="muted">Ответ пуст</span>}</div>
          {shown && <Readings rows={[
            ['Токены',num(a.output_tokens)],['Время',units(a.elapsed,'с',2)],['Темп',units(a.tps,'ток/с',1)],
            ['Первый фрагмент',units(a.ttft_ms,'мс')],['Пик VRAM',bytes(a.peak_vram_bytes)],
            ['Проверка',a.correct==null?'Нужна оценка':a.correct?'Верно':'Ошибка'],
            ['Повторения',a.repetition==null?'Мало текста':units(100*a.repetition,'%',1)]]}/>}
          {shown && !!a.flags.length && <p className="muted">{a.flags.join('. ')}</p>}
          <Button icon={Trophy} variant={a.id===best?'primary':'default'} onClick={()=>task(async()=>{
            await api('rate',{id:a.id,score:5,winner:job.id});reveal(true);await refresh()
          })}>{best===a.id?'Ваш выбор':'Лучший ответ'}</Button>
          {shown && <>
            <div className="row">{[1,2,3,4,5].map(n=><Button key={n} variant={a.score===n?'primary':'default'} disabled={busy}
              onClick={()=>task(async()=>{await api('rate',{id:a.id,score:n});await refresh()})}>{n}</Button>)}</div>
            {a.role!=='teacher' && <Button icon={MessageCircle} onClick={()=>go('chat',a.model+'/'+(a.checkpoint||'last'))}>Открыть чат</Button>}
          </>}
        </div>
      </Panel>)}
    </div>
  </div>
}

export function Compare(){
  const {jobs,study,show,busy,current,launch}=useLab()
  const before = study!.snapshot || study!.params.student
  const models=jobs.filter(j=>j.kind==='train' && j.result.item_id)
  const [choice,setChoice]=useState('')
  const model=choice||models[0]?.result.item_id
  const [prompt,setPrompt]=useState('')
  const [expected,setExpected]=useState('')
  const [tokens,setTokens]=useState(64)
  const [blind,setBlind]=useState(true)
  const [withTeacher,setTeacher]=useState(false)
  const last=jobs.find(j=>j.kind==='distill_compare')
  const teacher=study!.params.teachers[0]
  return <>
    {model ? <Panel title="Один вопрос трём моделям">
      <div className="stack">
        <div className="grid2">
          <Selector items={models} value={model} change={setChoice}/>
          <NumberField label="Предел ответа, токены" value={tokens} min={1} max={8192} onChange={setTokens}/>
        </div>
        <Field label="Вопрос для сравнения"><textarea rows={3} value={prompt} onChange={e=>setPrompt(e.target.value)}/></Field>
        <Field label="Эталонный ответ, если известен"><input value={expected} onChange={e=>setExpected(e.target.value)}/></Field>
        <div className="split">
          <Toggle checked={blind} onChange={setBlind}>Скрыть названия до выбора победителя</Toggle>
          <Button icon={Play} disabled={!!current || !prompt.trim()} busy={busy} variant="primary"
            onClick={()=>launch('distill_compare','Сравнение трёх ответов',{model,prompt,expected,blind,options:{max_tokens:tokens}})}>Сравнить ответы</Button>
        </div>
        <p className="muted small">Версии загружаются по одной. Студия ограничивает ответ учителя настройками его профиля.</p>
        {last && <JobProgress id={last.id}/>}
      </div>
    </Panel> : <Empty title="Нет версии после обучения" actions={<Button onClick={()=>show('train')}>К обучению</Button>}>
      Когда будет готова первая контрольная точка, здесь можно будет сравнить три ответа.
    </Empty>}
    {last?.status==='completed' && <Comparison job={last} key={last.id}/>}
    <Panel title="Распределения следующего токена">
      <div className="stack">
        {model && teacher.backend==='forge' && teacher.weights &&
          <Toggle checked={withTeacher} onChange={setTeacher}>Сравнить с учителем вместо исходной версии</Toggle>}
        <Distributions teacher={withTeacher || !model ? teacher.model : before} student={model||before}
          teacherCheckpoint={withTeacher||!model?teacher.checkpoint:'last'}/>
      </div>
    </Panel>
  </>
}

function Accuracy({v}:{v:number|null|undefined}){
  return <>{v==null?'Нет данных':units(v*100,'%',1)}</>
}

export function Diagnose(){
  const {study,choices,jobs,launch,current,busy,fork}=useLab()
  const models=jobs.filter(j=>j.kind==='train' && j.result.item_id)
  const [choice,setChoice]=useState('')
  const model=choice||models[0]?.result.item_id
  const [category,select]=useState('')
  const [final,seal]=useState(false)
  const [limit,setLimit]=useState(64)
  const testJobs=jobs.filter(j=>j.kind==='distill_eval' && !!j.params.final===final)
  const get=(id?:string)=>testJobs.find(j=>j.status==='completed' && (id ? j.params.model===id :
    [study!.snapshot,study!.params.student].includes(j.params.model)) &&
    (final || (j.params.categories?.[0]||'')===category) && j.params.options.max_tokens===limit)
  const before=get()
  const after=model ? get(model):undefined
  const baseline:Dict[]=before?.result.categories||[]
  const following:Dict[]=after?.result.categories||[]
  const rows=following.length?following:baseline
  const examples:Dict[]=after?.result.cases||before?.result.cases||[]
  const weak=rows.find(r=>r.accuracy!=null && r.accuracy<1)
  const run=(key?:string)=>launch('distill_eval',final?'Итоговая проверка':'Диагностика ученика',
    {model:key,final,categories:category?[category]:undefined,options:{max_tokens:limit}})
  return <>
    <Panel title="Найти слабые стороны">
      <div className="stack">
        <div className="grid3">
          {model && <Selector items={models} value={model} change={setChoice}/>}
          {!final && <Field label="Категория"><select value={category} onChange={e=>select(e.target.value)}>
            <option value="">Все категории</option>
            {choices.categories?.map((s:string)=><option key={s}>{s}</option>)}
          </select></Field>}
          <NumberField label="Предел ответа, токены" min={1} max={8192} value={limit} onChange={setLimit}/>
        </div>
        <Toggle checked={final} onChange={seal}>Итоговая серия · {study!.final} вопросов</Toggle>
        <p className="secondary">{final?'Итоговая серия предназначена для проверки после выбора параметров. Студия покажет только сводку.':
          'Диагностическая серия содержит '+study!.tests+' заданий. Проверка учитывает формальные ограничения и совпадение с эталоном.'}</p>
        <div className="row"><Button icon={Play} busy={busy} disabled={!!current}
          onClick={()=>run()} variant="primary">Проверить до обучения</Button>
          {model && <Button icon={Play} busy={busy} disabled={!!current} onClick={()=>run(model)}>Проверить после обучения</Button>}</div>
        {testJobs[0] && <JobProgress id={testJobs[0].id}/>}
      </div>
    </Panel>
    {rows.length>0 && <Panel title="Результаты по категориям">
      <div className="stack">
        <div className="table-wrap"><table><thead><tr><th>Навык</th><th>Заданий</th><th>До</th><th>После</th>
          <th>Изменение</th><th>По критериям</th><th>95 % интервал</th></tr></thead><tbody>
          {rows.map(r=>{
            const first=baseline.find(b=>b.category===r.category)?.accuracy
            const second=following.find(b=>b.category===r.category)?.accuracy
            const delta=first==null||second==null?null:second-first
            return <tr key={r.category}><td>{r.category}</td><td>{r.checked} из {r.count}</td><td><Accuracy v={first}/></td>
              <td><Accuracy v={second}/></td><td className={delta && delta>0?'positive':''}>{delta==null?'Нет пары':units(delta*100,'п. п.',1)}</td>
              <td><Accuracy v={r.rubric}/></td><td>{r.interval?num(100*r.interval[0])+'–'+num(100*r.interval[1])+' %':'Мало данных'}</td></tr>
          })}
        </tbody></table></div>
        <p className="muted small">Доля верных среди проверяемых ответов. Интервал Уилсона отражает неопределённость при небольшом числе заданий. Оценка по критериям равна средней доле выполненных формальных условий.</p>
        {!final && weak && <div className="split"><p>Следующая цель · {weak.category}</p>
          <Button icon={GitBranch} onClick={()=>fork({student:model||study!.params.student,checkpoint:'last',count:200,fixed:[],
            goal:'Отработать навык «'+weak.category+'» на новых заданиях. Не повторять контрольные примеры.',
            category:weak.category,plan:[{...study!.params.plan[0],topic:weak.category,count:200}]})}>Подготовить следующий цикл</Button></div>}
        {!final && examples.filter(c=>c.correct===false).slice(0,15).map((c,i)=><details className="fold" key={i}>
          <summary>{c.category} · {c.prompt}</summary>
          <p className="ds-quote">{c.text||'Ответ пуст'}</p>{c.expected && <p>Эталон · {c.expected}</p>}
          <p className="secondary">{c.reasons.join('. ')}</p></details>)}
      </div>
    </Panel>}
  </>
}

export function History(){
  const {studies,study,select,jobs}=useLab()
  const {go}=useStudio()
  return <>
    <Panel title="Эксперименты и версии">
      <div className="table-wrap"><table><thead><tr><th>Название</th><th>Версия</th><th>Создано</th><th>Задания</th><th>Профиль</th></tr></thead>
        <tbody>{studies.map(s=><tr key={s.id}>
          <td><Button variant="ghost" onClick={()=>select(s.id)}>{s.name}<ArrowRight/></Button></td>
          <td>v{s.version}</td><td>{dateTime(s.created)}</td><td>{num(s.count)}</td><td>{s.profile||'Свой'}</td>
        </tr>)}</tbody></table></div>
      {!studies.length && <p className="muted">Сохраните программу, чтобы вернуться к ней позже.</p>}
    </Panel>
    {study && <Panel title={'Журнал · '+study.name}>
      <div className="stack">
        {jobs.map(j=><div className="ds-event" key={j.id}>
          <div><Button variant="ghost" onClick={()=>go('queue',j.id)}>{j.name}</Button>
            <small>{dateTime(j.created)} · {duration(j.result.elapsed)}</small>
            {j.error && <Notice tone="error">{j.error}</Notice>}</div>
          <Status value={j.status}/>
          {j.kind==='train' && <Report id={j.id}/>}
        </div>)}
        {!jobs.length && <p className="muted">В этом эксперименте ещё нет запущенных задач.</p>}
      </div>
    </Panel>}
  </>
}
