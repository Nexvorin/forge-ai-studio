import { useState } from 'react'
import { Boxes, Braces, ChevronRight, Download, Gauge, Network, Play, Save } from 'lucide-react'
import { active, api, byKind, exportText, num, useAction, useQuery, useStudio, type Dict, type Item, type Job, type Schedule } from './studio'
import { Button, Empty, Field, ItemField, JobProgress, Loading, Modal, Notice, Page, Panel, TabBar, Toggle } from './ui'
import { blocked, CheckpointField, eligible, mutableModel } from './modelTools'
import { ArchitectureOptions, StopOptions, TrainingOptions } from './TrainingOptions'
import { cautions, findBenchmark, PlanReadings } from './ResourcePlan'
import Wizard from './Wizard'
import { LanguageProfiles } from './reforge/LanguageProfiles'
import { PipelineDialog } from './Pipeline'
import { Mixture, type SourceWeight } from './Mixture'
import NetworkMap from './NetworkMap'
import { ScheduleFields } from './runs'
import './builder.css'

type BuilderProps = { tuning: boolean, defaults: Dict, item?: Item, job?: Job, base?: Item, initialTokenizer?: Item, checkpoint: string, proposal?:Dict }
const presetTitle = (name: string) => name === 'tiny' ? 'Минимальная' : 'Около ' + name.replace('M',' млн').replace('B',' млрд')
const phases = [['simple', 'Простой'], ['expert','Эксперт'], ['research','Исследование']] as [string,string][]
const adjustments:Record<string,string> = {lr:'Темп обучения',batch_size:'Микропакет',steps:'Шаги',accumulation:'Накопление',gradient_checkpointing:'Пересчёт активаций'}
function readProposal(encoded: string) {
  try {
    const value = JSON.parse(decodeURIComponent(encoded))
    if (value && typeof value === 'object' && Object.keys(value).length && Object.entries(value).every(
      ([k,v]) => Object.hasOwn(adjustments,k) && (k === 'gradient_checkpointing' ? typeof v === 'boolean' : Number.isFinite(v))
    )) return value as Dict
  } catch { /* Malformed proposals must not change the copied training settings. */ }
}

export default function ModelBuilder({ tuning = false }: { tuning?: boolean }) {
  const { state, target, go } = useStudio()
  const [id, version, encoded] = target.split('/')
  const item = state.items.find(row => row.id === id)
  const job = state.jobs.find(row => row.id === id && ['benchmark','train'].includes(row.kind))
  const models = state.items.filter(mutableModel)
  // The model list can reorder while another run finishes. Pin the ID when
  // this route opens, even for an implicit selection made by the studio.
  const [baseId] = useState(()=>tuning ? job?.params.base || id || models[0]?.id : undefined)
  const base = baseId ? models.find(m => m.id === baseId) : undefined
  const tokenId = base?.meta.tokenizer_id || job?.params.tokenizer || item?.meta.tokenizer_id || (item?.kind === 'tokenizer' ? item.id : '')
  const initialTokenizer = tokenId ? state.items.find(row => row.id === tokenId) : byKind(state.items, 'tokenizer')[0]
  const defaults = useQuery<Dict>('estimate', { config: {}, train: {} })
  if (job?.params.distill_id) return <Page title="Обучение ученика">
    <Notice>Для повторного запуска нужны настройки исходной дистилляции.</Notice>
    <Button onClick={() => go('distill',job.params.distill_id)}>Открыть дистилляцию</Button>
  </Page>
  const proposal = job && version === 'proposal' ? readProposal(encoded) : undefined
  if (version === 'proposal' && !proposal) return <Page title="Параметры помощника">
    <Notice tone="warn">Предложение нельзя применить. Проверьте параметры и доступность исходного эксперимента.</Notice>
    <Button onClick={() => go('experiments',id)}>К эксперименту</Button>
  </Page>
  if (tuning && !base) return <Page title="Дообучение">
    <Empty title={baseId ? 'Для этой версии недоступно дообучение' : 'Выберите исходные веса'} icon={Boxes}
      actions={<><Button icon={Download} onClick={() => go('models')}>Открыть модели</Button>
        <Button icon={Network} onClick={() => go('create')}>Создать с нуля</Button></>}>
      Подойдут контрольная точка эксперимента, совместимый каталог Transformers или импортированная копия MyAI. Веса в GGUF доступны для генерации.
    </Empty>
  </Page>
  if (!defaults.data) return defaults.error ? <Notice tone="error">{defaults.error}</Notice> : <Loading text="Получаем параметры движка"/>
  return <Builder defaults={defaults.data} tuning={tuning} item={item} job={job} base={base} initialTokenizer={initialTokenizer}
    proposal={proposal} checkpoint={(!proposal && version) || job?.params.checkpoint || 'last'}/>
}

function Builder({ tuning, defaults, item, job, base, initialTokenizer, checkpoint: initialVersion, proposal }: BuilderProps) {
  const { state, submit, refresh, go, toast, expert, setExpert } = useStudio()
  const { busy, run, error } = useAction()
  const template = job?.params || (item?.kind === 'model' && item.meta.draft ? item.meta : undefined)
  const [tokenId, setToken] = useState(initialTokenizer?.id || '')
  const tokenizer = state.items.find(row => row.id === tokenId)
  const vocab_size = tokenizer?.meta.vocab_size || defaults.config.vocab_size
  const [version, setVersion] = useState(initialVersion)
  const [research,setResearch]=useState(false)
  const level=expert?(research?'research':'expert'):'simple'
  const setLevel=(next:string)=>{
    setResearch(next==='research')
    if((next!=='simple')!==expert)setExpert(next!=='simple')
  }
  const [name, setName] = useState(() => (job ? job.name + ' · копия' : base ? base.name + ' · версия' : template ? item?.name : 'Новая модель')?.slice(0, 160) || '')
  const [preset, setPreset] = useState(template ? 'custom' : 'tiny')
  const [custom, setCustom] = useState<Dict>(template?.config || defaults.config)
  const [train, setTrain] = useState<Dict>(() => {
    const device = state.settings.device || defaults.train.device
    const prefs = {device, threads:state.settings.threads || defaults.train.threads, precision:device === 'cpu' ? 'fp32' : 'bf16'}
    const actual = { ...defaults.train, ...(template?.train || prefs), ...(item?.kind === 'recipe' && { seed: item.meta.seed }), ...proposal, auto_batch: false }
    return !template && tuning ? { ...actual, lr: .00005 } : actual
  })
  const [schedule, setSchedule] = useState<Schedule>({})
  const [limits, setLimits] = useState<Dict>(() => Object.fromEntries(Object.entries(job?.params.limits || {}).filter(([,v]) => v != null)))
  const [sources, setSources] = useState<SourceWeight[]>(() => {
    if (template?.sources?.length) return template.sources
    if (item?.kind === 'recipe') return item.meta.sources
    const data = state.items.filter(eligible)
    const source = (item?.kind === 'dataset' && eligible(item) ? item : data.find(row => row.id === initialTokenizer?.meta.dataset_id)) || data[0]
    return source ? [{ id: source.id, weight: 50 }] : []
  })
  const [showJSON, setShowJSON] = useState(false)
  const [pipeline,setPipeline] = useState(false)
  const [revision, setRevision] = useState(0)
  const [benchId, setBenchId] = useState('')
  const [autoBatch, setAutoBatch] = useState(false)
  const bench = state.jobs.find(row => row.id === benchId)
  const variants = useQuery<Dict>('presets', tuning ? null : { vocab_size })
  const config = base?.meta.config || (preset === 'custom' ? { ...custom, vocab_size } : variants.data?.[preset])
  const query = useQuery<Dict>('estimate', config ? { config, train } : null, 0, 160)
  const plan = query.data
  const display = plan || (query.loading ? query.previous : undefined)
  const selected = sources.filter(s => s.weight > 0)
  const measured = plan && findBenchmark(state.jobs, plan, selected, tokenId, base?.id)
  const flags = plan ? cautions(plan, state.hardware, { ...state.settings, ...limits }, state.root) : []
  const gpuReason = blocked(train.device, state.hardware)
  const unsupported = !tokenizer || !selected.length || selected.some(s => !state.items.some(d => d.id === s.id && eligible(d)))
  const missingReplies = train.mode.includes('sft') && selected.some(s => state.items.find(d => d.id === s.id)?.meta.chats === 0)
  const cannotStart = !name.trim() || !plan || unsupported || missingReplies || Boolean(gpuReason)
  const benchBusy = Boolean(bench && active(bench))
  const params = {
    ...(base && { base: base.id, checkpoint: version }),
    config: plan?.config, train: plan?.train, tokenizer: tokenId, sources: selected, limits,
  }
  function changeConfig(key: string, value: unknown) {
    setCustom({ ...config, [key]: value })
    setPreset('custom')
  }
  function start(kind: 'train' | 'benchmark' | 'draft') {
    run(async () => {
      if (kind === 'draft') {
        const draft = await api<Item>('create_model', { ...params, name: name.trim() })
        await refresh()
        go('models', draft.id)
      } else if (kind === 'benchmark') {
        const task = await submit('benchmark', name.slice(0, 145) + ' · замер', { ...params, train: { ...plan?.train, auto_batch: autoBatch } })
        setBenchId(task.id)
      } else {
        const task = await submit('train', name.trim(), params, schedule)
        go('train', task.id)
      }
    })
  }
  const canMeasure = !cannotStart && !benchBusy && (autoBatch || !flags.length)
  const defaultButton = <Button icon={Play} type="submit" variant="primary" busy={busy} disabled={cannotStart || flags.length > 0}>
    {schedule.run_at || schedule.after?.length ? 'Запланировать обучение' : tuning ? 'Начать дообучение' : 'Начать обучение'}
  </Button>
  const choosePreset = (key: string) => {
    if (key === 'custom') setCustom(config)
    setPreset(key)
    setTrain({ ...train, sequence_length: 0 })
  }
  return <Page className="builder" title={tuning ? 'Дообучение' : 'Создание модели'}
    subtitle={tuning ? 'Результат сохранится отдельно. Исходная версия останется без изменений.' : 'Декодер Transformer со случайной инициализацией весов'}
    actions={<><TabBar label="Уровень настройки" value={level} tabs={phases} onChange={setLevel}/>
        {variants.data && <Wizard variants={variants.data} train={train} sources={sources} tokenizer={tokenizer} currentLimits={limits}
          onApply={(key, nextTrain, override, nextSources) => {
            setPreset(key)
            setTrain(nextTrain)
            setLimits({ ...limits, ...override })
            setSources(nextSources)
            setRevision(v => v + 1)
          }}/>}</>}>
    <form className="columns" onSubmit={e => { e.preventDefault(); if (!busy && !cannotStart && !flags.length) start('train') }}
      onKeyDown={e => { if (e.key === 'Enter' && e.target instanceof HTMLInputElement && ['number','text'].includes(e.target.type)) e.preventDefault() }}>
      <div className="stack">
        {proposal && job && <Notice>Параметры помощника применены к копии «{job.name}». {Object.entries(proposal).map(([k,v]) =>
          adjustments[k] + ' · ' + (typeof v === 'boolean' ? (v ? 'вкл.' : 'выкл.') : v)).join(', ')}.{' '}
          <button className="text-link" type="button" onClick={() => go(tuning ? 'tune' : 'create',job.id)}>Вернуть исходные</button>
        </Notice>}
        {!tuning&&<details className="fold profile-fold"><summary>Подобрать настройки под устройство</summary>
          <LanguageProfiles mode={train.mode} device={train.device} limits={limits} vocab={vocab_size}
            action={({preset,plan},disabled)=><Button disabled={disabled} onClick={()=>{
              setPreset(preset)
              setTrain({...plan.train,seed:train.seed,prompts:train.prompts})
              setRevision(v=>v+1)
              toast('Профиль применён. Проверьте параметры перед запуском.')
            }}>Применить профиль</Button>}/>
        </details>}
        <Panel title={tuning ? 'Исходная модель' : 'Архитектура'}>
          <div className="stack">
            {base && <div className="grid2">
              <ItemField label="Модель" kind="model" value={base.id} filter={mutableModel} onChange={id => go('tune',id)}/>
              <CheckpointField model={base} value={version} onChange={setVersion}/>
            </div>}
            <div className="grid2">
              <Field label={tuning ? 'Название версии' : 'Название модели'}><input required maxLength={160} value={name} onChange={e => setName(e.target.value)}/></Field>
              {!tuning && <Field label="Размер модели" hint="Фактическое число параметров зависит от словаря.">
                <select value={preset} onChange={e => choosePreset(e.target.value)} disabled={!variants.data}>
                  {Object.keys(variants.data || {}).map(key => <option key={key} value={key}>{presetTitle(key)}</option>)}
                  <option value="custom">Собственная конфигурация</option>
                </select>
              </Field>}
              <ItemField label="Токенизатор" kind="tokenizer" value={tokenId} disabled={tuning} onChange={setToken}
                hint={tokenizer ? 'В словаре ' + num(vocab_size) + ' токенов' + (tuning ? ' · закреплён за моделью' : '') : undefined}/>
              {config && <div className="builder-architecture">
                <strong>{num(config.layers)} × {num(config.width)} · {config.kv_heads === 1 ? 'MQA' : config.heads !== config.kv_heads ? 'GQA' : 'MHA'}</strong>
                <small>Глубина × ширина · контекст {num(config.context)}</small>
              </div>}
            </div>
            {!tokenizer && <Notice tone="warn">Для расчёта взят словарь на {num(vocab_size)} токенов. Для запуска нужен свой словарь. <button type="button" className="text-link" onClick={() => go('tokenizers')}>Открыть токенизаторы</button></Notice>}
            {variants.error && <Notice tone="error">{variants.error}</Notice>}
            {config && !tuning && (level !== 'simple' || preset === 'custom') && <ArchitectureOptions values={config} change={changeConfig}/>}
            {config && level === 'research' && <div className="row">
              <Button icon={Braces} onClick={() => setShowJSON(true)}>Конфигурация JSON</Button>
              {plan && <Button icon={Download} onClick={() => run(async () => {
                const file = await exportText('forge-config.json', JSON.stringify({ config: plan.config, train: plan.train }, null, 2), 'application/json')
                if (file) toast('Конфигурация сохранена')
              })}>Сохранить JSON</Button>}
            </div>}
            {query.error && <Notice tone="error">{query.error}</Notice>}
            {display && (level==='simple' ? <details className="fold"><summary>Схема модели и размеры тензоров</summary>
              <div aria-busy={query.loading}><NetworkMap plan={display}/></div>
            </details> : <div aria-busy={query.loading}><NetworkMap plan={display}/></div>)}
          </div>
        </Panel>
        <Panel title="Обучающие данные">
          <Mixture sources={sources} set={setSources} seed={train.seed} setSeed={seed => setTrain({ ...train, seed })}
            tokenizer={tokenizer} totalTokens={plan?.total_tokens}/>
        </Panel>
        <TrainingOptions key={revision} train={train} set={setTrain} config={config || defaults.config} tuning={tuning} expert={level !== 'simple'}/>
        <Panel title="Ограничения и запуск">
          <div className="stack">
            <StopOptions train={train} set={setTrain} limits={limits} setLimits={setLimits}/>
            <details className="fold"><summary>Время запуска и зависимости в очереди</summary>
              <ScheduleFields value={schedule} set={setSchedule}/>
            </details>
            {state.queue_paused && <Notice tone="warn">Очередь на паузе. Новая задача будет ждать возобновления.</Notice>}
          </div>
        </Panel>
      </div>
      <aside className="stack builder-plan">
        <Panel title="Расчёт ресурсов">
          <div className="stack">
            {display ? <div className="stack plan-readings" aria-busy={query.loading}><PlanReadings plan={display} measured={measured} limits={limits}/></div> : query.error || variants.error ?
              <Notice tone="error">{query.error || variants.error}</Notice> : <Loading text="Расчёт параметров"/>}
            {flags.map(message => <Notice key={message} tone="warn">{message}</Notice>)}
            {gpuReason && <Notice tone="warn">{gpuReason}</Notice>}
            {missingReplies && <Notice tone="warn">Для SFT нужны диалоги с ответами в каждом наборе. Исключите источники без диалогов или выберите все токены.</Notice>}
            {unsupported && <small>Для запуска выберите доступный токенизатор и обучающий набор с положительным весом.</small>}
            <Button icon={Gauge} busy={benchBusy} disabled={!canMeasure || busy}
              onClick={e => { if (e.currentTarget.form?.reportValidity()) start('benchmark') }}>Быстрый тест производительности</Button>
            <Toggle checked={autoBatch} onChange={setAutoBatch} hint="До 4 попыток от заданного размера в меньшую сторону.">Подобрать микропакет при замере</Toggle>
            {bench && <JobProgress id={bench.id} compact/>}
            {bench?.status === 'completed' && !measured && <div className="stack tight">
              <small>Последний замер · {num(bench.result.tps)} ток/с, микропакет {num(bench.result.batch_size)}. Параметры отличаются от текущих.</small>
              {bench.params.train.auto_batch && bench.result.batch_size !== train.batch_size &&
                <Button onClick={() => setTrain({ ...train, batch_size: bench.result.batch_size })}>Применить микропакет {num(bench.result.batch_size)}</Button>}
            </div>}
            {error && <Notice tone="error">{error}</Notice>}
          </div>
        </Panel>
        <div className="builder-buttons">
          {defaultButton}
          <Button disabled={cannotStart || busy || benchBusy} onClick={e => {
            if (e.currentTarget.form?.reportValidity()) setPipeline(true)
          }}>Настроить цепочку</Button>
          {!tuning && <Button icon={Save} disabled={!tokenizer || !plan || !name.trim() || busy}
            onClick={() => start('draft')}>Сохранить проект</Button>}
          {tuning && base && <Button variant="ghost" onClick={() => go('test', base.id + '/' + version)}>Проверить исходную модель<ChevronRight/></Button>}
        </div>
      </aside>
    </form>
    {pipeline && <PipelineDialog origin={{training:params,name,schedule}} close={() => setPipeline(false)}/>}
    {showJSON && <ConfigDialog config={config} train={train} tuning={tuning} onClose={() => setShowJSON(false)} apply={next => {
      if (!tuning) { setCustom(next.config); setPreset('custom') }
      setTrain(next.train)
      setRevision(v => v + 1)
      setShowJSON(false)
    }}/>}
  </Page>
}

function ConfigDialog({ config, train, tuning, apply, onClose }: {
  config: Dict, train: Dict, tuning: boolean, apply: (plan: Dict) => void, onClose: () => void
}) {
  const [json, setJSON] = useState(JSON.stringify({ config, train }, null, 2))
  const { run, error, busy } = useAction()
  return <Modal title="Конфигурация модели" onClose={onClose} className="wide" actions={
    <Button variant="primary" busy={busy} onClick={() => run(async () => {
      let value: Dict
      try { value = JSON.parse(json) } catch { throw new Error('Проверьте скобки и запятые в JSON.') }
      if (!value?.config || !value?.train) throw new Error('Нужны оба раздела, config и train.')
      if (tuning && Object.keys(config).some(key => value.config[key] !== config[key])) throw new Error('Архитектура закреплена за исходной моделью.')
      if (!tuning && value.train.mode?.startsWith('lora')) throw new Error('Для LoRA нужна модель с весами.')
      if (value.train.objective && value.train.objective !== 'standard') throw new Error('Для этой целевой функции откройте раздел дистилляции.')
      if (value.train.auto_batch) throw new Error('Автоподбор микропакета доступен только при замере.')
      if (value.config.vocab_size !== config.vocab_size) throw new Error('Размер словаря должен совпадать с токенизатором.')
      apply(await api('estimate', value))
    })}>Проверить и применить</Button>
  }>
    <div className="stack">
      <small>Вставьте сохранённый JSON или измените значения. Данные и ограничения ресурсов останутся прежними.</small>
      <textarea data-focus spellCheck={false} aria-label="Конфигурация JSON" className="mono" rows={18} value={json} onChange={e => setJSON(e.target.value)}/>
      {error && <Notice tone="error">{error}</Notice>}
    </div>
  </Modal>
}
