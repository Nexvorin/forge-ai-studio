import { useState } from 'react'
import { Blend, Eye, FlaskConical, Play, Plus, Settings2, StepForward, X } from 'lucide-react'
import { active, dateTime, kindText, num, trained, useAction, useStudio, type Dict, type Item, type Job } from '../studio'
import { Button, CopyButton, Empty, Field, ItemField, JobProgress, Modal, Notice, Page, Panel, TabBar, Toggle } from '../ui'
import { blocked, CheckpointField, hasAdapter, mutableModel } from '../modelTools'
import { AnswerStats, defaultGeneration, GenerationOptions, Rating, visibleText } from '../Generation'
import { JobControls } from '../runs'
import Diagnosis, { Probabilities } from '../Diagnosis'
import Distributions from '../Distributions'
import TestSuite, { ArenaTests } from '../TestSuite'
import '../testing.css'

type Choice = { model:string, checkpoint:string }
const tabs: [string,string][] = [['arena','Арена'],['evaluate','Автотесты'],['lab','Лаборатория'],['logits','Логиты']]
const isLab = (job:Job) => job.kind === 'diagnose' || (job.kind === 'generate' && !job.params.chat)

function ArenaResponse({job}:{job:Job}) {
  const { state } = useStudio()
  const [shown,show] = useState(!job.params.blind)
  const answers:Dict[] = job.result.answers
  const cols = answers.length > 2 ? 'multi' : 'grid2'
  return <div className="stack">
    <div className="split"><h2>Ответы · {num(answers.length)}</h2>
      {!shown && <Button icon={Eye} onClick={() => show(true)}>Раскрыть модели</Button>}
    </div>
    <p className="secondary" style={{whiteSpace:'pre-wrap'}}>{job.params.prompt}</p>
    <div className={cols + ' arena-cards'}>
      {answers.map((answer,index) => {
        const model = state.items.find(item => item.id === answer.model)
        const version = answer.checkpoint === 'last' ? 'Последняя' : answer.checkpoint === 'best' ? 'Лучшая' : answer.checkpoint
        return <Panel key={answer.id} title={shown ? model?.name || 'Модель недоступна' : 'Ответ ' + (index+1)} actions={<CopyButton text={answer.text}/>}>
          <div className="stack">
            {shown && <small>{version}</small>}
            <div className="arena-response">{visibleText(answer.text) || <small>Ответ не содержит текста.</small>}</div>
            <Rating id={answer.id} score={answer.score}/>
            {shown && <><hr/><AnswerStats result={answer} backend={model?.meta.backend}/></>}
          </div>
        </Panel>
      })}
    </div>
    {!shown && <small>Порядок ответов перемешан. Названия и показатели откроются после раскрытия моделей.</small>}
    {shown && <ArenaTests answers={answers}/>}
  </div>
}

function Arena({ choices,options,target,disabled }: {choices:Choice[],options:Dict,target?:Job,disabled:boolean}) {
  const {state,submit} = useStudio()
  const [blind,setBlind] = useState(target ? Boolean(target.params.blind) : true)
  const [prompt,setPrompt] = useState(target?.params.prompt || '')
  const [task,setTask] = useState(target?.id)
  const {run,busy,error} = useAction()
  const job = state.jobs.find(row => row.id === task)
  const waiting = Boolean(job && active(job))
  const duplicates = new Set(choices.map(c => c.model + '/' + c.checkpoint)).size !== choices.length
  const invalid = duplicates || !prompt.trim() || disabled || waiting
  return <div className="stack">
    <Panel>
      <form className="stack" onSubmit={e => { e.preventDefault(); if (invalid) return
        run(async () => {
          const result = await submit('arena','Арена · версий ' + choices.length,{models:choices,prompt,blind,options})
          setTask(result.id)
        })
      }}>
        <Field label="Общий запрос"><textarea required rows={3} value={prompt} onChange={e => setPrompt(e.target.value)} maxLength={200000}/></Field>
        <div className="split">
          <Toggle checked={blind} onChange={setBlind}>Скрыть названия и перемешать ответы</Toggle>
          <Button icon={Blend} type="submit" variant="primary" disabled={invalid} busy={busy}>Сравнить ответы</Button>
        </div>
        {duplicates && <Notice tone="warn">Выберите разные модели или разные контрольные точки.</Notice>}
        <small>Версии загружаются последовательно. Запрос, начальное число и параметры выборки одинаковы. Даже при одинаковых параметрах разные токенизаторы могут разбить вопрос по-разному.</small>
        {error && <Notice tone="error">{error}</Notice>}
        <JobProgress id={job?.id}/>
        {waiting && <JobControls job={job!}/>}
      </form>
    </Panel>
    {!!job?.result?.answers?.length && <ArenaResponse job={job} key={job.id}/>}
  </div>
}

function Lab({choice,model,options,setOptions,target,disabled}:{
  choice:Choice,model:Item,options:Dict,setOptions:(next:Dict)=>void,target?:Job,disabled:boolean
}) {
  const {state,submit} = useStudio()
  const [prompt,setPrompt] = useState<string>(target?.params.prompt || '')
  const [task,setTask] = useState(target?.id)
  const {run,busy,error} = useAction()
  const job = state.jobs.find(row => row.id === task)
  const pending = Boolean(job && active(job))
  const cannotRun = disabled || !prompt.trim() || pending || busy
  const matches = job && job.params.model === choice.model && job.params.checkpoint === choice.checkpoint && job.params.prompt === prompt
  const latest = matches && job?.status === 'completed' && job.kind === 'generate' ? job.result : undefined
  const prefix: number[] = latest?.output_ids || []
  const exhausted = latest && (latest.finish_reason !== 'length' || latest.output_tokens + latest.input_tokens >= latest.context)
  const start = (mode:'diagnose'|'generate'|'step') => run(async () => {
    const diagnosis = mode === 'diagnose'
    const next = await submit(diagnosis ? 'diagnose' : 'generate', (diagnosis ? 'Диагностика · ' : 'Генерация · ') + model.name.slice(0,135),{
      ...choice,prompt,options:{...options,...(mode === 'step' && {max_tokens:1,prefix_ids:prefix})},
    })
    setTask(next.id)
  })
  return <div className="stack">
    <Panel title="Следующий токен">
      <div className="stack">
        <Field label="Начало текста"><textarea rows={3} maxLength={200000} value={prompt} onChange={e => setPrompt(e.target.value)}/></Field>
        <div className="grid2">
          <Field label={'Температура · ' + num(options.temperature,2)} hint="0 выбирает лидера. При росте температуры распределение становится ровнее.">
            <input type="range" min={0} max={Math.max(2,options.temperature)} step={.05} value={options.temperature} onChange={e => setOptions({...options,temperature:+e.target.value})}/>
          </Field>
          <Field label={'Top-P · ' + num(options.top_p,2)} hint="Остаются наиболее вероятные токены до достижения порога суммарной вероятности.">
            <input type="range" min={.01} max={1} step={.01} value={options.top_p} onChange={e => setOptions({...options,top_p:+e.target.value})}/>
          </Field>
        </div>
        <div className="row">
          <Button variant="primary" icon={FlaskConical} disabled={cannotRun} onClick={() => start('diagnose')}>Диагностика</Button>
          <Button icon={StepForward} disabled={cannotRun || !!exhausted} onClick={() => start('step')}>Следующий токен</Button>
          <Button icon={Play} disabled={cannotRun} onClick={() => start('generate')}>Сгенерировать заново</Button>
          {prefix.length > 0 && <Button variant="ghost" disabled={pending} onClick={() => setTask(undefined)}>Сбросить шаги</Button>}
        </div>
        <small>Диагностика показывает вероятности и активации для исходного запроса, карта внимания охватывает до 64 последних токенов. Повторное нажатие «Следующий токен» продолжает последовательность по идентификаторам, даже если символ ещё не собран.</small>
        {exhausted && <Notice>Достигнут конец ответа или контекста. Для повторной генерации сбросьте шаги.</Notice>}
        {error && <Notice tone="error">{error}</Notice>}
        <JobProgress id={job?.id}/>
        {pending && <JobControls job={job!}/>}
      </div>
    </Panel>
    {job?.status === 'completed' && <Panel title={job.kind === 'diagnose' ? 'Результат диагностики' : 'Продолжение'}>
      <div className="stack">
        <small>«{job.params.prompt}» · T {num(job.params.options.temperature,3)} · Top-P {num(job.params.options.top_p,4)} · Top-K {num(job.params.options.top_k)}</small>
        {!matches && <Notice>Показан предыдущий результат. Запустите анализ для текущего запроса.</Notice>}
        {job.kind === 'diagnose' ? <Diagnosis key={job.id} result={job.result}/> : <>
          <div className="lab-text">{visibleText(job.result.text) || 'Пока нет декодированного текста.'}</div>
          <small>Идентификаторы продолжения · {(job.result.output_ids || []).join(' ') || 'нет'}</small>
          <AnswerStats result={job.result} compact/>
          <Probabilities entries={job.result.probabilities}/>
        </>}
      </div>
    </Panel>}
  </div>
}

export default function Test() {
  const { state,target,go } = useStudio()
  const [id,version,other,second] = target.split('/')
  const selected = state.jobs.find(row => row.id === id)
  const requestedSuite = state.items.some(row => row.kind === 'suite' && row.id === id)
  const candidates = state.items.filter(trained)
  const initial = candidates.find(row => row.id === (selected?.params.model || id)) || candidates[0]
  const fallback = (model?:Item):Choice => ({model:model?.id || '',checkpoint:'last'})
  const [tab,setTab] = useState<string>(selected?.kind === 'compare_logits' ? 'logits' : selected?.kind === 'evaluate' || requestedSuite ? 'evaluate' : selected && isLab(selected) ? 'lab' :
    !other && !selected && target && initial && mutableModel(initial) ? 'lab' : 'arena')
  const [choices,setChoices] = useState<Choice[]>(() => selected?.kind === 'compare_logits' ? [
    {model:selected.params.teacher,checkpoint:selected.params.teacher_checkpoint || 'last'},
    {model:selected.params.student,checkpoint:selected.params.student_checkpoint || 'last'},
  ] : selected?.params.models || [
    { model:initial?.id || '',checkpoint:version || selected?.params.checkpoint || 'last' },
    other ? {model:other,checkpoint:second || 'last'} : fallback(candidates.find(item => item.id !== initial?.id) || initial),
  ])
  const [options,setOptions] = useState<Dict>(() => {
    const value = {...defaultGeneration,chat:tab !== 'lab',...selected?.params.options}
    delete value.prefix_ids
    return value
  })
  const [show,setShow] = useState(false)
  const [draft,setDraft] = useState(options)
  const direct = ['lab','logits'].includes(tab)
  const pool = direct ? state.items.filter(mutableModel) : candidates
  const count = tab === 'arena' ? choices.length : tab === 'logits' ? 2 : 1
  const chosen = choices.slice(0,count).map((value,index) => pool.some(item => item.id === value.model) ? value : fallback(pool[index] || pool[0]))
  const models = chosen.map(choice => pool.find(item => item.id === choice.model))
  const model = models[0]
  const cpuOnly = models.some(row => row?.meta.inference_only)
  const settings = cpuOnly ? {...options,device:'cpu'} : options
  const reason = blocked(settings.device,state.hardware)
  const history = state.jobs.filter(row => tab === 'lab' ? isLab(row) : row.kind === (tab === 'logits' ? 'compare_logits' : tab))
  const disabled = Boolean(reason || models.some(row => !row))
  function set(index:number,choice:Choice) {
    setChoices(choices.map((previous,i) => index === i ? choice : previous))
  }
  return <Page title="Тестирование" actions={<>
    {history.length > 0 && <select aria-label="История проверок" className="run-select" value={history.some(h => h.id === id) ? id : ''} onChange={e => go('test',e.target.value)}>
      <option disabled value="">История проверок</option>
      {history.map(row => <option key={row.id} value={row.id}>{dateTime(row.created)} · {kindText[row.kind]} · {row.name}</option>)}
    </select>}
    {tab !== 'logits' && model && <Button icon={Settings2} onClick={() => { setDraft(settings); setShow(true) }}>Параметры генерации</Button>}
  </>}>
    <TabBar tabs={tabs} label="Вид проверки" value={tab} onChange={next => {
      setTab(next)
      setOptions({...options,chat:next !== 'lab'})
    }}/>
    {!model ? <Empty icon={FlaskConical} title={direct ? 'Нужны модели с доступом к слоям' : 'Добавьте модель с весами'}
      actions={<Button onClick={() => go('models')}>Мои модели</Button>}>
      {direct ? 'Для анализа вероятностей и активаций выберите локальные веса Forge. Для GGUF доступны арена и автотесты.' : 'Сравнивайте модели или разные контрольные точки. После первого запуска здесь появится история результатов.'}
    </Empty> : <>
      <Panel>
        <div className="stack">
          <div className={count === 1 ? 'single-pick' : 'grid2 compare-picks'}>
            {chosen.map((choice,i) => <div className="testing-choice" key={i}>
              <ItemField label={count === 1 ? 'Модель' : 'Версия ' + (i+1)} kind="model" filter={direct ? mutableModel : trained}
                value={choice.model} onChange={model => set(i,{model,checkpoint:'last'})}/>
              <CheckpointField model={models[i]} value={choice.checkpoint} onChange={checkpoint => set(i,{...choice,checkpoint})}/>
              {i > 1 && <Button icon={X} variant="ghost" title={'Убрать версию ' + (i+1)} onClick={() => setChoices(choices.filter((_,index) => i !== index))}/>}
            </div>)}
          </div>
          <div className="split">
            {tab !== 'logits' && <small>{settings.device.toUpperCase()} · T {num(settings.temperature,2)} · Top-P {num(settings.top_p,3)} · до {num(settings.max_tokens)} ток. · начальное число {num(settings.seed)}</small>}
            {tab === 'arena' && count < 8 && <Button variant="ghost" icon={Plus} onClick={() => setChoices([...choices,fallback(pool[count] || model)])}>Добавить версию</Button>}
          </div>
          {cpuOnly && <small>В сравнении участвует GGUF. Для всех версий выбран CPU.</small>}
          {reason && tab !== 'logits' && <Notice tone="warn">{reason}</Notice>}
        </div>
      </Panel>
      {tab === 'arena' && <Arena choices={chosen} options={settings} disabled={disabled} target={selected?.kind === 'arena' ? selected : undefined}/>}
      {tab === 'evaluate' && <TestSuite model={model} checkpoint={chosen[0].checkpoint} options={settings} disabled={disabled} target={selected?.kind === 'evaluate' ? selected : undefined}/>}
      {tab === 'lab' && <Lab model={model} choice={chosen[0]} options={settings} setOptions={setOptions} disabled={disabled} target={selected && isLab(selected) ? selected : undefined}/>}
      {tab === 'logits' && <Panel title="Распределения следующего токена">
        <Distributions teacher={chosen[0].model} student={chosen[1].model} teacherCheckpoint={chosen[0].checkpoint} studentCheckpoint={chosen[1].checkpoint}
          initial={selected?.kind === 'compare_logits' ? selected : undefined}/>
      </Panel>}
    </>}
    {show && <Modal title="Параметры генерации" className="wide" onClose={() => setShow(false)} actions={
      <Button variant="primary" form="sampling" type="submit" disabled={draft.context === 1 || !!blocked(draft.device,state.hardware)}>Применить</Button>}>
      <form id="sampling" onSubmit={e => { e.preventDefault(); setOptions(draft); setShow(false) }}>
        <GenerationOptions model={model} value={draft} set={setDraft} cpuOnly={cpuOnly} hasLoRA={models.some(hasAdapter)}/>
      </form>
    </Modal>}
  </Page>
}
