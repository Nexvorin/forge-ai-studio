import { useState } from 'react'
import { ArrowRight, Calculator } from 'lucide-react'
import { api, bytes, duration, num, shortNum, units, useAction, useQuery, useStudio, type Dict, type Item, type Job } from './studio'
import { Button, Field, Modal, Notice, NumberField, Readings, Toggle } from './ui'
import { DeviceField, blocked, eligible } from './modelTools'
import { trainingPacks, type SourceWeight } from './Mixture'
import { cautions, findBenchmark } from './ResourcePlan'

type Props = {
  variants: Dict, train: Dict, sources: SourceWeight[], tokenizer?: Item, currentLimits: Dict,
  onApply: (key: string, train: Dict, limits: Dict, sources: SourceWeight[]) => void,
}
type Option = { key:string, plan:Dict, measured?:Job, tokens:number, joules?:number }
const GiB = 2 ** 30
const languages: Record<string, [string,string]> = {
  ru:['Русский','Почему небо голубое?'], en:['Английский','Why is the sky blue?'],
  mixed:['Несколько языков','Как сказать «голубое небо» по-английски? Translate it back to Russian.'],
  custom:['Свой пример',''],
}
const goals = {
  balance:['Баланс','Середина списка по числу параметров среди подходящих архитектур.'],
  tokens:['Больше токенов','Наибольший ожидаемый объём данных за отведённое время среди измеренных вариантов.'],
  large:['Больше параметров','Самая крупная из конфигураций, которые укладываются в расчётные лимиты памяти и диска.'],
  energy:['Экономия энергии','Наименьшее отношение мощности GPU к числу токенов в секунду по замерам.'],
  compact:['Меньше памяти','Наименьшая потребность в памяти для выбранного устройства.'],
}
type Goal = keyof typeof goals

function compare(options:Option[], goal:Goal) {
  const measured = options.filter(o => o.measured)
  const energy = measured.filter(o => o.joules != null)
  const memory = (o:Option) => o.plan.vram_bytes || o.plan.ram_bytes
  const ranked: Record<Goal, Option | undefined> = {
    compact: [...options].sort((a,b) => memory(a) - memory(b))[0],
    balance: options[Math.floor((options.length-1) / 2)],
    tokens: measured.sort((a,b) => b.tokens - a.tokens || b.measured!.result.tps - a.measured!.result.tps)[0],
    large: options.at(-1),
    energy: energy.sort((a,b) => a.joules! - b.joules!)[0],
  }
  const keys = [goal,...Object.keys(goals).filter(k => k !== goal)] as Goal[]
  const rows = new Map<Option,Goal[]>()
  for (const key of keys) {
    const option = ranked[key]
    if (option) rows.set(option,[...rows.get(option) || [],key])
  }
  return { rows:[...rows], measured:measured.length, energy:energy.length, available:!!ranked[goal] }
}

export default function Wizard(props:Props) {
  const [shown, setShown] = useState(false)
  return <>
    <Button icon={Calculator} onClick={() => setShown(true)}>Подобрать по ресурсам</Button>
    {shown && <Configuration {...props} close={() => setShown(false)}/>}
  </>
}

function Configuration({ variants, train, onApply, sources, tokenizer, currentLimits, close }:Props & {close:()=>void}) {
  const { state } = useStudio()
  const { hardware, settings } = state
  const { run, busy, error } = useAction()
  const [device,setDevice] = useState(train.device as string)
  const [seconds,setSeconds] = useState(train.max_seconds || 3600)
  const [fit,setFit] = useState(false)
  const [mode,setMode] = useState(train.mode as string)
  const [goal,setGoal] = useState<Goal>('balance')
  const [language,setLanguage] = useState(document.documentElement.lang === 'en' ? 'en' : 'ru')
  const [sample,setSample] = useState(languages[language][1])
  const [addSample,setAddSample] = useState(false)
  const datasets = state.items.filter(eligible)
  const [source,setSource] = useState(sources.length === 1 ? sources[0].id : '')
  const selected = source && (sources.length !== 1 || sources[0].id !== source || !sources[0].weight) ? [{id:source,weight:50}] : sources
  const active = selected.filter(s => s.weight > 0)
  const corpus = datasets.filter(d => active.some(s => s.id === d.id))
  const noAnswers = mode === 'sft' && corpus.some(d => d.meta.chats === 0)
  const unsupported = blocked(device,hardware)
  const count = corpus.reduce((sum,d) => sum + (d.meta.languages?.[language] || 0),0)
  const example = useQuery<Dict>('inspect_tokenizer',tokenizer && sample.trim() ? {tokenizer:tokenizer.id,text:sample.trim()} : null,0,250)
  const [ram,setRam] = useState(currentLimits.ram_gb || settings.ram_gb || Math.max(.1, Math.floor(hardware.ram.free / GiB * .8)))
  const suggested = (dev:string) => {
    const gpu = hardware.gpus.find(g => g.index === Number(dev.split(':')[1] || 0))
    return currentLimits.vram_gb || settings.vram_gb || Math.max(.1, Math.floor((gpu?.free || 0) / GiB * .9))
  }
  const [vram,setVram] = useState(() => suggested(device))
  const [options,setOptions] = useState<Option[]>()
  const limits = { ram_gb:ram, ...(device !== 'cpu' && {vram_gb:vram}) }
  const [index,setIndex] = useState(0)
  const prompts = [...new Set([...(train.prompts || []),...(addSample && sample.trim() ? [sample.trim()] : [])])]
  const next:Dict = { ...train, mode, device, max_seconds:seconds, prompts, sequence_length:0,
    whole_examples:mode === 'sft' && Boolean(train.whole_examples),
    precision:device === train.device ? train.precision : device === 'cpu' ? 'fp32' : 'bf16' }
  async function choose() {
    const matched: Option[] = []
    for (const [key,config] of Object.entries(variants)) {
      let plan = await api('estimate',{config,train:next})
      const measured = findBenchmark(state.jobs,plan,active,tokenizer?.id || '')
      const speed = measured?.result.tps
      if (speed && fit) {
        const steps = Math.min(1e9, Math.max(1, Math.floor(.9 * seconds * speed / plan.tokens_per_step)))
        plan = await api('estimate',{config,train:{...next,steps,warmup_steps:Math.min(steps,next.warmup_steps)}})
      }
      if (cautions(plan,hardware,{...settings,...currentLimits,...limits},state.root).length) continue
      const tokens = speed ? Math.min(plan.total_tokens, seconds * speed) : plan.total_tokens
      const joules = measured?.result.power > 0 ? measured?.result.power / speed : undefined
      matched.push({key,plan,measured,tokens,joules})
    }
    setIndex(0)
    setOptions(matched.sort((a,b) => a.plan.parameters - b.plan.parameters))
  }
  const choices = options && options.length ? compare(options,goal) : null
  const chosen = choices?.rows[index]?.[0]
  return <Modal key={choices ? 'results' : 'input'} title="Подбор конфигурации" onClose={close} className="wide" actions={chosen && <>
    <Button onClick={() => setOptions(undefined)}>Изменить условия</Button>
    <Button variant="primary" icon={ArrowRight} onClick={() => { onApply(chosen.key,chosen.plan.train,limits,selected); close() }}>Применить в конструкторе</Button>
  </>}>
    {choices && chosen ? <div className="stack">
      <div role="status">В расчётных пределах · {num(options?.length)} из {num(Object.keys(variants).length)}. Совместимых замеров · {num(choices.measured)}.</div>
      {!choices.available && <Notice tone="warn">Для приоритета «{goals[goal][0]}» ещё нет замеров. Показаны варианты по памяти.</Notice>}
      <div className="table-wrap" role="region" aria-label="Подходящие архитектуры" tabIndex={0}>
        <table className="wizard-results">
          <thead><tr><th>Вариант</th><th>Параметры</th><th>Токены</th><th>RAM</th>{device !== 'cpu' && <th>VRAM</th>}</tr></thead>
          <tbody>{choices.rows.map(([option,why],i) => <tr key={option.key} className={index === i ? 'selected' : ''}>
            <td><label><input type="radio" name="choice" checked={index === i} onChange={() => setIndex(i)}/>
              {why.map(k => goals[k][0]).join(' · ')}</label></td>
            <td data-name="Параметры">{num(option.plan.parameters)}</td><td data-name="Токены">{option.measured ? '≈ ' : 'до '}{shortNum(option.tokens)}</td>
            <td data-name="RAM">{bytes(option.plan.ram_bytes)}</td>{device !== 'cpu' && <td data-name="VRAM">{bytes(option.plan.vram_bytes)}</td>}
          </tr>)}</tbody>
        </table>
      </div>
      <small>{choices.rows[index][1].map(k => goals[k][1]).join(' ')}</small>
      <Estimate option={chosen} sources={active} tokenizer={tokenizer}/>
      {!choices.energy && <small>Для сравнения по энергии нужны измерения скорости и мощности GPU.</small>}
      <small>Лимит времени · {duration(seconds)}. Объём «до» ограничен шагами и токенами без учёта времени. Проверки и досрочная остановка могут сократить обучение.</small>
    </div> : <form onSubmit={e => {e.preventDefault(); if (!busy) run(choose)}}>
      <fieldset className="stack wizard-input" disabled={busy} onChange={() => setOptions(undefined)}>
        <div className="grid2">
          <Field label="Назначение"><select value={mode} onChange={e => setMode(e.target.value)}>
            <option value="pretrain">Продолжение текста · все токены</option>
            <option value="sft">Ответы в диалогах · SFT</option>
          </select></Field>
          <Field label="Обучающие данные"><select value={source} onChange={e => setSource(e.target.value)}>
            {sources.length !== 1 && <option value="">{sources.length ? 'Смесь из конструктора' : 'Выбрать позднее'}</option>}
            {datasets.map(d => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select></Field>
          <Field label="Язык"><select value={language} onChange={e => {setLanguage(e.target.value);setSample(languages[e.target.value][1])}}>
            {Object.entries(languages).map(([id,[title]]) => <option key={id} value={id}>{title}</option>)}
          </select></Field>
          <Field label="Проверка словаря"><input maxLength={256} value={sample} onChange={e => setSample(e.target.value)}/></Field>
        </div>
        <div className="stack tight">
          {corpus.length > 0 && ['ru','en'].includes(language) && <small className={count ? '' : 'warning'}>Документов с меткой «{languages[language][0]}» в выбранных наборах · {num(count)}. Язык обучения зависит от самих текстов.</small>}
          {example.data && <small>{tokenizer?.name} · {num(example.data.count)} токенов, {num(example.data.chars_per_token,2)} символа на токен. {example.data.reversible ? 'Фраза восстановлена точно.' : 'При восстановлении фраза изменилась.'}</small>}
          {example.error && <Notice tone="warn">{example.error}</Notice>}
          {!tokenizer && <small>Чтобы проверить фразу, выберите токенизатор в конструкторе.</small>}
          <Toggle checked={addSample} onChange={setAddSample}>Добавить пример в контрольные запросы обучения</Toggle>
        </div>
        {noAnswers && <Notice tone="warn">В каждом источнике для SFT нужны диалоги с ответами.</Notice>}
        <div className="grid2">
          <DeviceField value={device} onChange={dev => {setDevice(dev);setVram(suggested(dev))}}/>
          <Field label="Приоритет"><select value={goal} onChange={e => setGoal(e.target.value as Goal)}>
            {Object.entries(goals).map(([id,[title]]) => <option value={id} key={id}>{title}</option>)}
          </select></Field>
          <NumberField label="Лимит времени, с" min={1} max={315360000} value={seconds} onChange={setSeconds} hint={Number.isFinite(seconds) ? duration(seconds) : ''}/>
          <NumberField label="Лимит RAM, ГиБ" min={.1} max={100000} step="any" value={ram} onChange={setRam}/>
          {device !== 'cpu' && <NumberField label="Лимит VRAM, ГиБ" min={.1} max={10000} step="any" value={vram} onChange={setVram}/>}
        </div>
        <Toggle checked={fit} onChange={setFit}>Изменить число шагов по замеру скорости с запасом 10 % времени</Toggle>
        <small>Без замера останется {num(train.steps)} шагов. Сравнение использует полное окно каждой архитектуры и текущий микропакет. Размер модели сам по себе не гарантирует качество ответов.</small>
        <Button busy={busy} type="submit" disabled={!!unsupported || noAnswers} variant="primary">Рассчитать варианты</Button>
        {error && <Notice tone="error">{error}</Notice>}
        {options?.length === 0 && <Notice tone="warn">Готовые конфигурации не помещаются. Уменьшите микропакет или пересмотрите ограничения.</Notice>}
      </fieldset>
    </form>}
  </Modal>
}

function Estimate({option,sources,tokenizer}:{option:Option,sources:SourceWeight[],tokenizer?:Item}) {
  const { state } = useStudio()
  const { plan,tokens,measured,joules } = option
  const { config,train } = plan
  const packs = trainingPacks(state.jobs,tokenizer)
  const total = sources.reduce((n,s) => n + s.weight,0)
  const seconds = measured ? plan.total_tokens / measured.result.tps : 0
  return <div className="stack tight">
    <h3>Блоки · {num(config.layers)} × {num(config.width)}. Головы внимания · {num(config.heads)}. Контекст · {num(config.context)}</h3>
    <div className="grid2">
      <Readings rows={[
        ['Устройство',train.device.toUpperCase() + ' · ' + train.precision.toUpperCase()],
        ['Размер FFN',num(config.ffn)], ['Диск для точек',bytes(plan.disk_bytes)],
      ]}/>
      <Readings rows={[
        ['Число шагов',num(train.steps)], ['Токенов за шаг',num(plan.tokens_per_step)],
        ['Время на весь объём',seconds ? duration(.8 * seconds) + ' — ' + duration(1.25 * seconds) : 'Нужен замер'],
      ]}/>
    </div>
    {measured && <small>Скорость · {units(measured.result.tps,'ток/с')}. Время на весь объём · токены / скорость, диапазон 80–125 % без проверок и записи.</small>}
    {joules != null && <small>Энергия GPU по последней мощности · {units(joules*tokens/3.6e6,'кВт·ч',5)}. На токен · {units(joules,'Дж',5)}.</small>}
    {sources.map(s => {
      const pack = packs.get(s.id)
      const n = pack?.train && tokens * s.weight / total / pack.train
      return <small key={s.id} className={n > 5 ? 'warning' : ''}>
        {state.items.find(d => d.id === s.id)?.name} · {n != null ? 'проходы по объёму обучающих токенов ' + (measured ? '≈ ' : 'до ') + num(n,2) : 'для оценки повторов нужен замер с этим словарём'}
      </small>
    })}
    {plan.warnings?.map((message:string) => <Notice tone="warn" key={message}>{message}</Notice>)}
  </div>
}
