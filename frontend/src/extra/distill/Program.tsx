import { useState } from 'react'
import { ArrowRight, Check, ChevronRight, CirclePlus, FileText, GitBranch, MessageCircle, Plus, Settings2, Trash2 } from 'lucide-react'
import { active, api, bytes, dateTime, duration, num, shortNum, units, useAction, useStudio, type Dict } from '../../studio'
import { Button, Empty, Field, ItemField, JobProgress, Meter, Notice, NumberField, Page, Panel, PathInput, Readings, Toggle } from '../../ui'
import { CheckpointField, eligible, mutableModel, NumericOptions } from '../../modelTools'
import { curriculum, method, profiles, stage, stageName, tabLabels, useLab } from './lab'

function Transfer({p}:{p:Dict}) {
  const { study, stats, show } = useLab()
  const generated = stats.tasks || 0
  const approved = stats.accepted || 0
  const complete = study?.phase === 'trained'
  return <div className="ds-transfer">
    <div className="ds-title">Метод передачи</div>
    {study ? <h3>{method(p)}</h3> : <Method/>}
    <svg viewBox="0 0 308 94" aria-hidden="true" className="ds-diagram">
      <g fill="none" stroke="currentColor" strokeWidth="1.4">
        {[0,1,2,3,4,5].map(i => <path key={i} d={'M8 '+(12+i*14)+' C76 '+(12+i*14)+' 69 47 121 47'} opacity={.38 + .1*i}/>)}
        {[0,1,2].map(i => <path key={i} d={'M180 47 C239 47 240 '+(25+i*22)+' 300 '+(25+i*22)} opacity={complete ? 1 : .65}/>)}
      </g>
      <g fill="currentColor">
        {[0,1,2,3,4,5].map(i=><circle key={i} cx="8" cy={12+i*14} r="3.2"/>)}
        {[0,1,2].map(i=><circle key={i} cx="300" cy={25+i*22} r="4"/>)}
      </g>
      <rect x="122" y="18" width="60" height="58" rx="8" fill="var(--input)" stroke="var(--control)"/>
      <g stroke={approved ? 'var(--ok)' : 'var(--accent)'} strokeLinecap="round" strokeLinejoin="round" fill="none" strokeWidth="2.5">
        <path d="M140 32h24v30h-24z"/><path d="M146 39h12M146 45h7M146 52l4 4 8-7"/>
      </g>
    </svg>
    <div className="ds-steps">
      <button onClick={()=>show('generate')}><strong>{study? num(generated) : num(p.count)}</strong>{study?'Создано':'Заданий'}</button>
      <button onClick={()=>show('review')}><strong>{study? num(approved) : 'Ручная'}</strong>{study?'Принято':'Проверка'}</button>
      <button onClick={()=>show('train')}><strong>{complete?'Готово':'SFT'}</strong>Обучение</button>
    </div>
  </div>
}

function Method(){
  const {draft,update} = useLab()
  return <select aria-label="Метод дистилляции" value={draft.method} onChange={e=>update({
    method:e.target.value,variants:e.target.value==='multi'?Math.max(2,draft.variants):1})}>
    <option value="sequence">По тексту ответов</option><option value="multi">Выбор ответа</option>
  </select>
}

function StudentCard(){
  const {go,state}=useStudio()
  const {study,draft,student,update}=useLab()
  const m=student?.meta
  return <div className="stack">
    <div className="ds-title"><span>Ученик</span><span className="muted">02</span></div>
    {study ? <h3>{student?.name}</h3> :
      <select aria-label="Модель-ученик" value={draft.student} onChange={e=>update({student:e.target.value,checkpoint:'last',context:0,max_tokens:0})}>
        <option value="">Выберите ученика</option>
        {state.items.filter(mutableModel).map(i=><option value={i.id} key={i.id}>{i.name}</option>)}
      </select>}
    {student ? <>
      <Readings rows={[
        ['Архитектура',m?.config.family + ' · ' + num(m?.config.layers) + ' сл.'],
        ['Параметры',shortNum(m?.parameters)],['Окно',units(m?.config.context,'ток.')],
        ['Словарь',num(m?.config.vocab_size)],['Исходный шаг',num(m?.step)]]}/>
      {!study && <CheckpointField model={student} value={draft.checkpoint} onChange={checkpoint=>update({checkpoint})}/>}
    </> : <>
      <p className="secondary">Нужна модель с весами и токенизатором. Исходные файлы сохранятся. Для обучения студия создаст копию.</p>
      <div className="row"><Button icon={Plus} onClick={()=>go('models')}>Добавить модель</Button></div>
    </>}
  </div>
}

function TeacherCard(){
  const {teacherList,study,draft,show,activeTeacher:t,chooseTeacher}=useLab()
  return <div className="stack">
    <div className="ds-title"><span>Учитель</span><span className="muted">01</span></div>
    {study ? <h3>{t?.name}</h3> : <select aria-label="Модель-учитель" value={draft.teachers[0] || ''}
      onChange={e=>chooseTeacher(e.target.value)}><option value="">Выберите профиль</option>
      {teacherList.map(m=><option key={m.id} value={m.id}>{m.name}</option>)}
    </select>}
    {t ? <Readings rows={[
      ['Подключение',t.info.backend],['Параметры',shortNum(t.info.parameters)],
      ['Темп',units(t.probe?.request.tps,'ток/с',1)],['Профиль',t.specialization],
      ['Проверка',t.probe?'Есть ответ':'Не проводилась']
    ]}/> : <p className="secondary">Добавьте профиль из библиотеки, подключите GGUF или выберите совместимый сервер на этом компьютере.</p>}
    <div className="row"><Button icon={t?Settings2:Plus} onClick={()=>show('teachers')}>{t?'Профили учителей':'Подключить учителя'}</Button></div>
  </div>
}

function Count(){
  const {draft,update}=useLab()
  return <NumberField label="Всего заданий" value={draft.count} min={1} max={draft.profile===profiles[6][0]?5000:100000}
      onChange={count=>update({count,...(draft.plan.length===1?{plan:[{...draft.plan[0],count}]}:{})})}/>
}

function ConfirmProgram(){
  const {draft,update,save,busy,activeTeacher,student}=useLab()
  const disabled = !activeTeacher || !student || !draft.license_confirmed
  return <div className="split distill-confirm">
    <Toggle checked={draft.license_confirmed} onChange={license_confirmed=>update({license_confirmed})}>
      Условия использования моделей и материалов разрешают обучение
    </Toggle>
    <Button icon={Check} variant="primary" disabled={disabled} aria-describedby={disabled ? 'program-required' : undefined}
      busy={busy} onClick={save}>Сохранить программу</Button>
  </div>
}

export function Overview(){
  const {study,draft,fresh,update,show,jobs,current,stats,usage,activeTeacher}=useLab()
  const {state}=useStudio()
  const canImport=state.external?.available || state.items.some(i=>i.meta.origin==='myai')
  const p = study?.params || draft
  const next = !study ? 'program' : study.phase==='trained'?'compare':study.phase==='packed'?'train':
    stats.total ? 'review' : 'generate'
  const actions = study ? <Button variant="primary" onClick={()=>show(next)}>{tabLabels[next]}<ChevronRight/></Button> :
    <Field label="Профиль">
      <select value={p.profile} onChange={e=>fresh(profiles.findIndex(v=>v[0]===e.target.value))}>
        {profiles.filter(([name],index)=>index!==6 || canImport || name===p.profile).map(([name])=><option key={name}>{name}</option>)}
      </select>
    </Field>
  return <>
    <Panel className="ds-overview">
      <div className="ds-stage">
        <div>{study ? <><span className="muted small">{stageName[study.phase]} · версия {study.version}</span>
          <h2>{study.name}</h2></> : <Field label="Название эксперимента"><input value={draft.name}
            onChange={e=>update({name:e.target.value})} maxLength={180}/></Field>}</div>
        {actions}
      </div>
      <div className="ds-machine"><TeacherCard/><Transfer p={p}/><StudentCard/></div>
      {!study && p.profile === profiles[6][0] && <Notice>Пилот на 50–100 заданий. Для полного набора предусмотрено до 5 000 примеров. Проверьте, что выбрали завершённую точку MyAI и нужную модель Qwen.</Notice>}
      {study ? <div className="ds-goal">
        <p>{p.goal}</p><div className="stack tight"><Meter value={(stats.tasks || 0)/p.count} label="Готовые задания"/>
          <div className="split"><span>{num(stats.tasks)} из {num(p.count)}</span><span className="muted">{num(stats.pending)} к проверке</span></div>
        </div></div> :
        <div className="ds-goal"><Field label="Чему научить ученика"><textarea rows={3} maxLength={4000} value={p.goal}
          onChange={e=>update({goal:e.target.value})}/></Field>
          <div className="stack tight"><Count/><Button onClick={()=>show('program')} icon={FileText}>Настроить программу</Button></div>
        </div>}
      {!study && <ConfirmProgram/>}
    </Panel>
    {study ? <div className="columns">
      <Panel title="Последние действия" actions={<Button variant="ghost" onClick={()=>show('history')}>История<ChevronRight/></Button>}>
        {!jobs.length ? <div className="stack"><p className="secondary">Программа сохранена. Начните с небольшой партии и оцените, подходит ли длина ответа ученику.</p>
          <div className="row"><Button onClick={()=>show('generate')}>Расчёт и проба<ArrowRight/></Button>
          <Button onClick={()=>show('diagnose')}>Проверить ученика</Button></div></div> :
          <div className="stack">{jobs.slice(0,4).map(j=><JobProgress key={j.id} id={j.id} compact/>)}</div>}
        {current?.latest.answer && <blockquote className="ds-quote">{current.latest.answer}</blockquote>}
      </Panel>
      <Panel title="Расход"><Readings rows={[[ 'Время',duration(usage.seconds)],['Запросы',num(usage.requests)],
        ['Токены',num(usage.tokens)],['Резерв запросов',num(usage.reserved)],['Файлы',bytes(usage.bytes)],
        ['Энергия GPU',units(usage.energy_kwh,'кВт·ч',5)]]}/></Panel>
    </div> : <div className="ds-note"><span>{activeTeacher?.info?.backend || 'Текстовая передача'} · У учителя и ученика могут быть разные словари.</span>
      <Button variant="ghost" onClick={()=>show('options')}>Бюджет и ограничения<ChevronRight/></Button></div>}
  </>
}

export function Student(){
  const {state,go}=useStudio()
  const {study,student,update,draft,show}=useLab()
  const [job,setJob]=useState<string>()
  const {submit}=useStudio()
  const {busy,run}=useAction()
  const config = student?.meta.config
  return <div className="grid2">
    <Panel>
      <StudentCard/>
      {student && <div className="stack ds-section">
        <Readings rows={[['Токенизатор',state.items.find(i=>i.id===student.meta.tokenizer_id)?.name],
          ['Ширина',num(config.width)],['Голов внимания',num(config.heads)],
          ['Позиции',config.position],['Веса',student.meta.origin],
          ['Версия',study?.params.checkpoint || draft.checkpoint]]}/>
        <div className="row"><Button icon={MessageCircle} onClick={()=>go('chat',student.id)}>Открыть чат</Button>
          <Button onClick={()=>show('diagnose')}>Диагностика</Button></div>
      </div>}
    </Panel>
    <Panel title={state.external?.available ? state.external.name : 'Мои модели'}>
      <div className="stack">
        {state.external?.available ? <>
          <Readings rows={[['Параметры',num(state.external.parameters)],['Контекст',num(state.external.context)],
            ['Словарь',num(state.external.vocab_size)],['Внешнее обучение',state.external.status==='completed'?'Завершено':
            state.external.status==='paused'?'Пауза':state.external.status==='running'?'Идёт обучение':'Нет статуса']]}/>
          <p className="secondary">Будут прочитаны текущие best.pt и ru.model. Настройки оптимизатора для нового запуска задаются отдельно.</p>
          {state.external.status!=='completed' && <Notice tone="warn">Внешнее обучение не завершено. Можно создать отдельную копию опубликованной промежуточной точки.</Notice>}
          <div><Button busy={busy} disabled={state.jobs.some(j=>j.id===job && active(j))} onClick={()=>run(async()=>{
            setJob((await submit('import_myai','MyAI-70M · импорт',{})).id)
          })}>Импортировать копию</Button></div>
          <JobProgress id={job} action={it=><Button onClick={()=>{update({student:it.id,context:0});show('overview')}}>Выбрать ученика</Button>}/>
        </> : <p className="secondary">Подойдут контрольная точка эксперимента, совместимый каталог Transformers или импортированная копия MyAI. Веса в GGUF доступны для генерации.</p>}
        <Button onClick={()=>go('models')}>Библиотека моделей<ChevronRight/></Button>
      </div>
    </Panel>
  </div>
}

export function Curriculum(){
  const {state}=useStudio()
  const {study,draft,update,choices,fork,launch,jobs,current,activeTeacher,student,show}=useLab()
  const p = study?.params || draft
  const proposal = jobs.find(j=>j.kind==='distill_plan')
  const change = (index:number,key:string,value:unknown) => update({plan:p.plan.map((v:Dict,i:number)=>i===index?{...v,[key]:value}:v)})
  const total = p.plan.reduce((sum:number,r:Dict)=>sum+r.count,0)
  const sourceList=state.items.filter(eligible)
  const supplied = Array.isArray(p.fixed) ? p.fixed.map((v:Dict)=>v.question+(v.expected?' ||| '+v.expected:'')).join('\n') : p.fixed
  return <>
    <Panel title="Учебная программа" actions={study ? <>
      <Button disabled={Boolean(current)} onClick={()=>launch('distill_plan','Предложение учебной программы')}>Составить с учителем</Button>
      <Button icon={GitBranch} onClick={()=>fork()}>Изменить в новой версии</Button>
    </> : <Button onClick={()=>show('overview')}>Выбор моделей<ChevronRight/></Button>}>
      <div className="stack">
        {study ? <p>{p.goal}</p> : <>
          <Field label="Чему научить ученика"><textarea value={p.goal} rows={3} onChange={e=>update({goal:e.target.value})}/></Field>
          <div className="grid3"><Count/><Field label="Метод"><Method/></Field>
            <NumberField label="Варианты ответа" value={p.variants} min={p.method==='multi'?2:1} max={8}
              onChange={variants=>update({variants,method:variants>1?'multi':'sequence'})}/></div>
        </>}
        {proposal && <JobProgress id={proposal.id}/>}
        {proposal?.result.plan && <div className="stack"><h3>Предложение учителя</h3>
          {proposal.result.plan.map((r:Dict,i:number)=><p key={i}>{i+1}. {r.topic} · {r.skill} · {r.count}</p>)}
          <div><Button onClick={()=>fork({plan:proposal.result.plan})}>Открыть для редактирования</Button></div></div>}
        <div className="split"><h3>Этапы · {num(total)} из {num(p.count)}</h3>
          {!study && <div className="row">
            <Button disabled={p.count<5} onClick={()=>update({plan:curriculum(p.count)})}>От простого к сложному</Button>
            <Button icon={Plus} onClick={()=>update({plan:[...p.plan,stage('Новая тема',1)], count:total+1})}>Добавить этап</Button>
          </div>}</div>
        {p.plan.map((v:Dict,i:number)=><div className="ds-course" key={i}>
          {study ? <>
            <div className="split"><h3>{i+1}. {v.topic}</h3><span className="accent">{num(v.count)} заданий</span></div>
            <p className="secondary">{[v.task,v.skill,v.subtopic,v.length,v.criterion].filter(Boolean).join(' · ')}</p>
            <p className="muted small">Уровень {v.level} · Вес {v.weight} · Шагов {v.steps} · LR {v.lr} · До {v.repeats} эпох</p>
          </> : <>
            <div className="ds-row">
              <Field label={'Тема '+(i+1)}><input value={v.topic} onChange={e=>change(i,'topic',e.target.value)}/></Field>
              <Field label="Тип задания"><select value={v.task} onChange={e=>change(i,'task',e.target.value)}>
                {Array.from(new Set<string>([v.task,...(choices.tasks || [])])).map(s=><option key={s}>{s}</option>)}
              </select></Field>
              <NumberField label="Задания" min={1} value={v.count} onChange={n=>{change(i,'count',n);update({count:total-v.count+n})}}/>
              <Button icon={Trash2} title="Удалить этап" disabled={p.plan.length===1} onClick={()=>update({
                count:total-v.count,plan:p.plan.filter((_:Dict,k:number)=>k!==i)})}/>
            </div>
            <details><summary>Навык, сложность и обучение</summary>
              <div className="stack">
                <div className="grid2">{[['subtopic','Подтема'],['skill','Навык'],['criterion','Критерий успеха'],['length','Длина ответа']].map(([key,title])=>
                  <Field key={key} label={title}><input value={v[key] || ''} onChange={e=>change(i,key,e.target.value)}/></Field>)}</div>
                <NumericOptions cols={3} values={v} onChange={(key,n)=>change(i,key,n)} fields={[
                  ['level','Уровень',1,5],['weight','Вес',.00001,100000,'Доля при смешивании','any'],['steps','Шаги',1,1e7],
                  ['lr','Скорость обучения',1e-8,.1,'Learning Rate','any'],['repeats','Максимум эпох',1,1000]]}/>
              </div></details>
          </>}
        </div>)}
        {total!==p.count && <Notice tone="warn">Распределите все задания между этапами.</Notice>}
      </div>
    </Panel>
    <div className="grid2">
      <Panel title="Свои задания">
        <div className="stack">
          <Field label="По одному вопросу в строке" hint="Эталон можно добавить через пробелы и три черты или вставить второй столбец из таблицы. Учитель его не увидит. Остальные задания он составит сам.">
            <textarea readOnly={Boolean(study)} rows={6} value={supplied} placeholder="Столица России? ||| Москва" onChange={e=>update({fixed:e.target.value})}/>
          </Field>
          {!study && <Button onClick={()=>update({fixed:supplied,count:supplied.split('\n').filter((s:string)=>s.trim()).length,
            plan:[{...p.plan[0], count:supplied.split('\n').filter((s:string)=>s.trim()).length}]})}
            disabled={!supplied.trim() || p.plan.length!==1}>Использовать только эти вопросы</Button>}
        </div>
      </Panel>
      <Panel title="Источники знаний">
        <div className="stack">
          <p className="secondary">Доступны только фрагменты обучающей выборки. В карточке ответа сохраняются исходный документ и границы цитаты.</p>
          {sourceList.length ? sourceList.filter(i=>!study||p.sources.includes(i.id)).map(i=>
            <Toggle key={i.id} disabled={!!study} checked={p.sources.includes(i.id)} onChange={v=>update({
              sources:v?[...p.sources,i.id]:p.sources.filter((k:string)=>k!==i.id)})}>{i.name} · {num(i.meta.train)} документов</Toggle>) :
            <p className="muted">Подготовьте документы в разделе данных, чтобы использовать их в ответах.</p>}
          {study && !p.sources.length && <p>Без дополнительных источников</p>}
        </div>
      </Panel>
    </div>
    {!study && <Panel><ConfirmProgram/></Panel>}
  </>
}

export function Options(){
  const {study,draft,update,student,teacherList,fork}=useLab()
  const p=study?.params || draft
  const limit=student?.meta.config.context || 131072
  const change=(k:string,v:unknown)=>update({[k]:v})
  const budget=(k:string,v:unknown)=>update({budget:{...p.budget,[k]:v}})
  return <>
    {study && <div className="split"><span>Настройки сохранены с программой.</span><Button icon={GitBranch} onClick={()=>fork()}>Редактировать копию</Button></div>}
    <fieldset disabled={Boolean(study)} className="ds-settings">
      <Panel title="Генерация и фильтры">
        <div className="stack">
          <div className="grid2"><Field label="Язык ответа"><select value={p.language} onChange={e=>change('language',e.target.value)}>
            <option value="ru">Русский</option><option value="en">Английский</option><option value="any">По заданию</option>
          </select></Field>
          <Field label="Стиль общения"><input value={p.style || ''} placeholder="Например, спокойно и кратко" onChange={e=>change('style',e.target.value)}/></Field></div>
          <NumericOptions values={p} onChange={change} fields={[
            ['seed','Начальное число',0,2147483647],['short_pct','Короткие ответы, %',0,100],
            ['context','Контекст ученика',0,limit,'0 выбирает до 512 токенов'],
            ['source_chars','Размер цитаты',64,20000,'В символах'],['min_tokens','Минимум токенов',1,limit],
            ['max_tokens','Максимум токенов',0,limit,'0 ограничивает только контекстом'],
            ['diversity','Разнообразие формулировок',0,2,'Выбор набора шаблонов',.1]]}/>
          <Field label="Дополнительная инструкция"><textarea value={p.template || ''} rows={3} onChange={e=>change('template',e.target.value)}/></Field>
          <Field label="Локальная модель эмбеддингов" hint="Необязательно. Каталог BERT для проверки близости вопросов на CPU.">
            <input value={p.embedding_model || ''} onChange={e=>change('embedding_model',e.target.value)}/>
          </Field>
        </div>
      </Panel>
      <div className="stack">
        <Panel title="Бюджет эксперимента"><div className="stack">
          <NumericOptions values={p.budget} onChange={budget} fields={[
            ['seconds','Время, с',1,31536000],['tokens','Токены генерации',1,1e10],
            ['disk_gb','Файлы, ГиБ',.001,1e5,'Отдельно от резерва диска','any'],['failures','Ошибок подряд',1,50]]}/>
          <Toggle checked={p.budget.energy_kwh!=null} onChange={v=>budget('energy_kwh',v?1:null)}>Ограничить энергию GPU</Toggle>
          {p.budget.energy_kwh!=null && <NumberField value={p.budget.energy_kwh} label="Энергия, кВт·ч" min={.000001} step="any"
            onChange={n=>budget('energy_kwh',n)}/>}
        </div></Panel>
        <Panel title="Независимая проверка"><div className="stack">
          <Field label="Модель-судья"><select value={study?p.judge?.id || '':p.judge || ''} onChange={e=>change('judge',e.target.value)}>
            <option value="">Без судьи</option>{teacherList.map(t=><option key={t.id} value={t.id}>{t.name}</option>)}
          </select></Field>
          {p.parent || study?.parent ? <p className="muted">Серия контрольных заданий унаследована от предыдущей версии.</p> :
          <>
            <ItemField label="Вопросы для диагностики" value={p.suite || ''} kind="suite" optional="Встроенная серия" onChange={id=>change('suite',id)}/>
            <NumericOptions values={study?{test_count:study.tests,final_count:study.final}:p} onChange={change}
              fields={[[ 'test_count','Встроенная диагностика',1,110],['final_count','Итоговая проверка',1,110]]}/>
          </>}
          <p className="muted">Проверочные задания исключены из запросов на генерацию.</p>
        </div></Panel>
      </div>
    </fieldset>
  </>
}
