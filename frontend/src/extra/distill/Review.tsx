import { useEffect, useState } from 'react'
import { Check, ChevronLeft, ChevronRight, CircleAlert, Clock3, Code2, MessageSquare, PackagePlus, Pencil, RefreshCw, X } from 'lucide-react'
import { active, api, num, units, useQuery, useStudio, type Dict } from '../../studio'
import { Button, Empty, Field, JobProgress, Loading, Modal, Notice, Panel, Readings, Reveal, TabBar } from '../../ui'
import { statuses, useLab } from './lab'
import { Preferences } from './Targets'

function Sandbox({item,close}:{item:Dict,close:()=>void}) {
  const {launch,current,busy}=useLab()
  const availability=useQuery<Dict>('distill_sandbox',{})
  const [name,rename]=useState(/def\s+(\w+)\s*\(/.exec(item.candidate.answer)?.[1]||'')
  const [tests,setTests]=useState('[{"args":[1,2],"expected":3}]')
  const [error,fail]=useState('')
  return <Modal title="Проверить функцию Python" onClose={close} actions={<>
    <Button onClick={close}>Отмена</Button>
    <Button variant="primary" disabled={!availability.data?.available || !!current || !name} busy={busy} onClick={()=>{
      try {
        const values=JSON.parse(tests)
        if(!Array.isArray(values)||!values.length||values.length>8)throw new Error()
        launch('distill_code','Проверка функции в WASI',{candidate:item.id,updated:item.updated,tests:values,function:name,confirmed:true})
        close()
      } catch { fail('Введите JSON-массив из 1–8 тестов с полями args и expected.') }
    }}>Запустить эти тесты</Button>
  </>}>
    <div className="stack">
      <p className="secondary">WASI устанавливается отдельно. Можно проверить ответ вручную. Разрешена одна простая функция Python и до 8 тестов без импорта, доступа к файлам и сети.</p>
      {availability.data && <Notice tone="warn">{availability.data.message}</Notice>}
      <pre className="ds-raw">{item.candidate.answer}</pre>
      <Field label="Функция"><input value={name} onChange={e=>rename(e.target.value)}/></Field>
      <Field label="Аргументы и ожидаемые значения"><textarea className="mono" rows={4} value={tests} onChange={e=>setTests(e.target.value)}/></Field>
      {(error||availability.error) && <Notice tone="error">{error||availability.error}</Notice>}
    </div>
  </Modal>
}

function Example({item:initial,reload}:{item:Dict,reload:()=>void}){
  // Keep the immediate decision until the versioned row is refreshed.
  // Locale-only updates of this row must leave the editable response intact.
  const [decision,replace]=useState<Dict>()
  const item=decision||initial
  const {study,current,launch,task,busy}=useLab()
  const {go,toast}=useStudio()
  const [editing,edit]=useState(false)
  const [code,test]=useState(false)
  const [comment,setComment]=useState(item.comment)
  const original=item.candidate.messages || [
    {role:'user',content:item.candidate.question},{role:'assistant',content:item.candidate.answer}]
  const [messages,change]=useState<Dict[]>(original)
  const check=item.validation
  const source=item.origin.source
  const teacher=study!.params.teachers.find((t:Dict)=>t.id===item.teacher)
  const choose=(action:string,params:Dict={})=>task(async()=>{
    replace(await api('distill_decide',{action,study:study!.id,id:item.id,updated:item.updated,comment,...params}))
    edit(false)
    reload()
    toast(action==='accept'?'Ответ принят':'Изменения сохранены','ok')
  })
  const locked=Boolean(current)||busy
  return <div className="stack">
    <div className="split">
      <div><h3>Задание {item.slot+1} · вариант {item.variant+1}</h3>
        <small>{teacher?.name} · {statuses[item.status]} · версия {item.revision+1}</small>
      </div>
      <div className="row">
        {check.verified && <span className="positive">Проверено по правилу</span>}
        <span className="muted">{num(check.student_tokens)} / {num(study!.params.context)} ток.</span>
      </div>
    </div>
    <div className="ds-dialogue">{messages.map((m,i)=>
      <div key={i}>
        <div className="ds-title">{m.role==='assistant'?'Ответ':m.role==='system'?'Инструкция':'Вопрос'}</div>
        {editing ? <textarea aria-label={'Реплика '+(i+1)} rows={m.role==='assistant'?5:2} value={m.content}
          onChange={e=>change(messages.map((row,k)=>i===k?{...row,content:e.target.value}:row))}/>:
          <p>{m.content||'Нет текста'}</p>}
      </div>)}</div>
    {item.origin.expected && <p className="ds-quote"><strong>Эталон</strong> · {item.origin.expected}</p>}
    {check.reasons?.length>0 && <Notice tone="error">{check.reasons.join('. ')}</Notice>}
    {check.flags?.length>0 && <Notice tone="warn">{check.flags.join('. ')}</Notice>}
    {source && <details><summary>Источник · {source.chapter || source.source} · {source.start}–{source.end}</summary>
      <p className="ds-quote">{source.text}</p><p>{source.position}</p>
      <Button onClick={()=>go('datasets',source.dataset+'/'+source.doc_id)}>Открыть фрагмент</Button>
    </details>}
    {item.judge && <div className="stack tight">
      <h3>Оценка модели</h3>
      <p>{item.judge.reason}</p>
      {!item.judge.independent && <Notice tone="warn">Судья совпадает с учителем. Оценка зависима.</Notice>}
      <Readings rows={Object.entries(item.judge.scores).map(([k,n])=>[
        ({accuracy:'Точность',completeness:'Полнота',clarity:'Понятность',relevance:'Соответствие запросу',language:'Язык',
          explanation:'Объяснение',grounding:'Опора на источник'} as Dict)[k]||k,num(Number(n))+' / 5'])}/>
    </div>}
    {check.python_tests && <Notice tone={check.python_tests.status==='passed'?'ok':'warn'}>
      {check.python_tests.message} {check.python_tests.passed} из {check.python_tests.total}
    </Notice>}
    {editing ? <div className="row">
      <Button variant="primary" disabled={locked} busy={busy} onClick={()=>choose('edit',{candidate:{messages}})}>Сохранить и проверить</Button>
      <Button onClick={()=>{edit(false);change(original)}}>Отмена</Button>
    </div> : <>
      <div className="row">
        <Button icon={Check} variant="primary" busy={busy} disabled={locked || !check.eligible || item.status==='accepted'} onClick={()=>choose('accept')}>Принять</Button>
        <Button icon={X} disabled={locked || item.status==='rejected'} onClick={()=>choose('reject')}>Отклонить</Button>
        <Button icon={Pencil} disabled={locked} onClick={()=>edit(true)}>Исправить</Button>
        <Button icon={RefreshCw} disabled={locked || item.status==='accepted'} onClick={()=>launch('distill_generate','Повторная генерация',{slot:item.slot})}>Перегенерировать</Button>
        <Button icon={Clock3} variant="ghost" disabled={locked} onClick={()=>choose('defer')}>Отложить</Button>
        <Button icon={CircleAlert} variant="ghost" disabled={locked} onClick={()=>choose('dispute')}>Спорный</Button>
        {/def\s+\w+\s*\(/.test(item.candidate.answer) && <Button disabled={locked} icon={Code2} onClick={()=>test(true)}>Проверить Python</Button>}
      </div>
      {(study!.params.variants>1 || item.revision>0 || item.status==='rejected') && <Preferences item={item}/>}
      <details className="fold"><summary>Оценка, комментарий и параметры ответа</summary>
        <div className="stack">
          <div className="row"><span>Оценка</span>{[1,2,3,4,5].map(n=>
            <Button key={n} variant={item.score===n?'primary':'default'} disabled={locked} onClick={()=>choose('rate',{score:n})}>{n}</Button>)}</div>
          <Field label="Комментарий"><textarea rows={2} value={comment} onChange={e=>setComment(e.target.value)}/></Field>
          <div><Button icon={MessageSquare} disabled={locked} onClick={()=>choose('comment')}>Записать комментарий</Button></div>
          <Readings rows={[[ 'Seed',item.origin.seed],['Токены учителя',num(item.origin.output_tokens)],
            ['Целевые токены ученика',num(check.answer_tokens)],['Время проверки',units(item.origin.review_seconds*1000,'мс',2)],
            ['Окончание ответа',item.origin.finish_reason],['Баллы сортировки',num(check.rank,3)]]}/>
          <pre className="ds-raw">{item.origin.prompt}</pre>
        </div>
      </details>
    </>}
    {code && <Sandbox item={item} close={()=>test(false)}/>}
  </div>
}

export default function Review(){
  const {study,stats,current,jobs,launch,task,reload:refresh,busy,show}=useLab()
  const {toast}=useStudio()
  const [filter,setFilter]=useState('pending')
  const [page,setPage]=useState(0)
  const [selected,setSelected]=useState('')
  const [query,search]=useState('')
  const [slot,focus]=useState<number>()
  const records=useQuery<Dict>('distill_rows',{study:study!.id,status:filter,limit:12,offset:page*12,query,slot},current?2200:0,90)
  const update=records.reload
  useEffect(()=>{
    window.addEventListener('forge-language',update)
    return ()=>window.removeEventListener('forge-language',update)
  },[update])
  const latest=jobs[0]
  useEffect(()=>{if(latest&&!active(latest))update()},[latest?.status,latest?.id,update,stats.total])
  useEffect(()=>{if(page>0 && records.data && records.data.total<=page*12)setPage(page-1)},[page,records.data])
  const reload=()=>{update();refresh()}
  const rows:Dict[]=records.data?.items || []
  const item=rows.find(r=>r.id===selected)||rows[0]
  const pack=jobs.find(j=>j.kind==='distill_pack')
  const total=records.data?.total||0
  const filters=Object.keys(statuses).map<[string,string]>(k=>[k,statuses[k]+' '+num(stats[k==='all'?'total':k])])
  if(!stats.total&&!current)return <Empty title="Ещё нет примеров" actions={<Button onClick={()=>show('generate')}>К генерации</Button>}>
    Создайте пробную партию и проверьте ответы до обучения.
  </Empty>
  return <>
    <Panel>
      <div className="stack">
        <div className="ds-totals">
          <div><small>Принято</small><strong className="positive">{num(stats.accepted)} / {num(stats.total)}</strong></div>
          <div><small>Дубликаты</small><strong>{num(stats.duplicates || 0)}</strong></div>
          <div><small>Пересечения</small><strong>{num(stats.leakage || 0)}</strong></div>
          <div><small>Средняя длина</small><strong>{units(stats.avg_tokens,'ток.',1)}</strong></div>
          <div><small>Целевые токены</small><strong>{num(stats.targets)}</strong></div>
        </div>
        <div className="split">
          <div className="row">
            <Button disabled={!!current || !stats.verified} onClick={()=>task(async()=>{
              const result=await api('distill_verified',{study:study!.id})
              toast('Принято по эталону или расчёту · '+result.accepted);reload()
            })}>Принять проверенные по эталону</Button>
            {study!.params.judge && <Button disabled={!!current || !stats.pending}
              onClick={()=>launch('distill_judge','Оценка моделью-судьёй',{limit:50})}>Оценить судьёй до 50 ответов</Button>}
          </div>
          <Button icon={PackagePlus} variant="primary" disabled={!!current||!stats.accepted} busy={busy}
            onClick={()=>launch('distill_pack','Сборка одобренных примеров')}>Собрать набор и копию</Button>
        </div>
        <details className="fold"><summary>Распределение качества и причины отклонения</summary>
          <Readings rows={[[ 'Подтверждены по правилам',num(stats.verified)],['Нужен человек',num(stats.quality?.review || 0)],
            ...Object.entries(stats.reasons||{}).map<[string,string]>(([k,v])=>[k,num(Number(v))])]}/>
        </details>
      </div>
    </Panel>
    {pack && <Panel title="Последняя сборка" actions={pack.status==='completed' &&
      <Button variant="primary" onClick={()=>show('train')}>К обучению<ChevronRight/></Button>}>
      <JobProgress id={pack.id}/>
      {pack.result.datasets?.map((v:Dict)=><Stage key={v.id} value={v}/>)}
    </Panel>}
    <TabBar label="Проверка примеров" tabs={filters} value={filter} onChange={s=>{setFilter(s);setPage(0);focus(undefined)}}/>
    <div className="ds-library">
      <Panel title="Очередь" actions={<span className="muted">{num(total)}</span>}>
        <div className="stack">
          <input type="search" placeholder="Поиск по тексту" aria-label="Поиск по примерам" value={query}
            onChange={e=>{search(e.target.value);setPage(0)}}/>
          {slot!=null && <Button onClick={()=>focus(undefined)}>Все вопросы<X/></Button>}
          <div className="ds-list">
            {rows.map(i=><button key={i.id} type="button" aria-pressed={item?.id===i.id} onClick={()=>setSelected(i.id)}>
              <span>{i.slot+1}. {i.candidate.question.slice(0,110)||'Повреждённый пример'}</span>
              <small>{statuses[i.status]} · {num(i.validation.student_tokens)} ток. · вариант {i.variant+1}</small>
            </button>)}
          </div>
          {records.error && <Notice tone="error">{records.error}</Notice>}
          {records.loading && <Loading/>}
          {total>12 && <div className="split">
            <Button icon={ChevronLeft} title="Назад" disabled={!page} onClick={()=>setPage(page-1)}/>
            <span>{page+1} из {Math.ceil(total/12)}</span>
            <Button icon={ChevronRight} title="Вперёд" disabled={(page+1)*12>=total} onClick={()=>setPage(page+1)}/>
          </div>}
        </div>
      </Panel>
      <Panel>
        {item ? <>
          {slot==null && study!.params.variants>1 && <div className="row ds-variant">
            <Button onClick={()=>{focus(item.slot);setFilter('all');setPage(0)}}>Сравнить все варианты этого вопроса</Button>
          </div>}
          <Example key={item.id+':'+item.updated} item={item} reload={reload}/>
        </> : records.loading ? <Loading/> : <Empty title="В этой группе нет ответов"
          actions={<Button onClick={()=>{setFilter('all');search('');setPage(0)}}>Посмотреть все</Button>}>
          {stats.accepted?'Можно собрать набор из принятых примеров.':'Выберите другую группу или сгенерируйте примеры.'}
        </Empty>}
      </Panel>
    </div>
  </>
}

function Stage({value}:{value:Dict}){
  const {go}=useStudio()
  return <div className="split">
    <Button variant="ghost" onClick={()=>go('datasets',value.id)}>Этап {value.stage+1} · {num(value.count)} примеров<ChevronRight/></Button>
    <Reveal path={value.path} label="Открыть папку"/>
  </div>
}
