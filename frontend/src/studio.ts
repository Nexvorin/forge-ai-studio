import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react'

export type PageId = 'home' | 'projects' | 'language' | 'vision' | 'imaging' | 'lessons' | 'models' | 'create' | 'search' | 'datasets' | 'prepare' | 'tokenizers' | 'train' | 'tune' | 'experiments' | 'test' | 'chat' | 'knowledge' | 'hardware' | 'storage' | 'settings' | 'queue' | 'evolution' | 'distill'
export type Preferences = { theme: 'dark' | 'light', splash: boolean, reduced: boolean, intro: boolean, compact: boolean, completed: number[] }
export type Dict = Record<string, any>
export type ItemKind = 'dataset' | 'tokenizer' | 'model' | 'knowledge' | 'download' | 'export' | 'recipe' | 'suite' | 'vision_dataset' | 'vision_model' | 'imaging_dataset' | 'imaging_model' | 'imaging_result' | 'imaging_encoder'
type RecordInfo = { id: string, name: string, created: number, updated: number, favorite: boolean, tags: string[], notes: string }
export type Item = RecordInfo & { kind: ItemKind, path: string, meta: Dict }
export type Job = RecordInfo & {
  kind: string, status: 'queued' | 'running' | 'paused' | 'stopped' | 'completed' | 'failed' | 'interrupted',
  started: number | null, ended: number | null, progress: number | null, stage: string,
  device: string, command: string, params: Dict, result: Dict, latest: Dict, error: string | null,
  priority: number, after: string[], run_at: number | null, guided?: string
}
export type Checkpoint = { name: string, step: number, tokens: number, metrics: Dict, best: boolean, last: boolean, path: string }
type Sensor = number | null
export type GPU = {
  physical_index?: number, cuda_index?: number | null, compute_capability?: string | null, visibility_blocked?: string | null
  index: number, name: string, util: Sensor, total: Sensor, used: Sensor, free: Sensor,
  temp: Sensor, memory_temp: Sensor, hotspot: Sensor, power: Sensor, limit: Sensor, fan: Sensor, clock: Sensor,
  mem_clock: Sensor, throttle: boolean | null, processes: { pid: number, name: string, used: Sensor }[], driver: string | null
  processes_known: boolean, blocked: string | null, training_blocked?: string | null, slowdown_temp: Sensor
}
export type Hardware = {
  cpu_only?: boolean
  time: number, gpus: GPU[], cpu: { name: string, util: Sensor, threads: number, cores: number, mhz: Sensor, temp: Sensor,
    processes?: { name: string, pid: number, util: Sensor, ram: Sensor }[] },
  ram: { total: number, used: number, free: number, peak: Sensor },
  disks: { path: string, total: number, free: number, used: number }[],
  read_bps: Sensor, write_bps: Sensor, written: Sensor, gpu_blocked: string | null
}
export type History = { metrics: Dict[], samples: Dict[], checkpoints: Checkpoint[], warnings: string[], hardware: Hardware[], packs?: { items: Dict[] }, environment?: Dict, metric_count?: number }
export type External = {
  name: string, path: string, log_path: string, available: boolean, status: 'running' | 'completed' | 'paused' | 'unknown',
  latest: Dict, history: Dict[], parameters: number, vocab_size: number, context: number,
  progress: number | null, updated: number | null
}
export type Chat = { id: string, name: string, model: string, checkpoint: string, knowledge: string | null, created: number, updated: number, options: Dict }
export type Message = { id: string, role: 'system' | 'user' | 'assistant', content: string, created: number, meta: Dict, score?: number }
export type StudioState = {
  items: Item[], jobs: Job[], hardware: Hardware, external: External | null, settings: Dict, interface: Preferences,
  chats: Chat[], activity: { time: number, text: string }[], queue_paused: boolean, root: string, version: string
}
export type ToastKind = 'ok' | 'error' | 'info'
export type Schedule = { priority?: number, after?: string[], run_at?: number | null }
export type Studio = {
  state: StudioState, refresh: () => Promise<void>, target: string, page: PageId,
  toast: (message: string, kind?: ToastKind) => void, go: (page: PageId, target?: string) => void,
  submit: (kind: string, name: string, params: Dict, schedule?: Schedule) => Promise<Job>,
  expert: boolean, setExpert: (value: boolean) => void,
  language: 'ru' | 'en', setLanguage: (language: 'ru' | 'en') => void,
  configure: (changes: Partial<Preferences>) => Promise<void>,
  learn: (lesson: number) => void,
}
declare global {
  interface Window {
    forge?: {
      setLanguage?: (language: 'ru' | 'en') => Promise<void>
      appearance?: (values: Pick<Preferences, 'theme' | 'splash' | 'reduced'>) => Promise<void>
      ready?: (logo: { x:number, y:number, width:number, height:number } | null) => void
      replay?: () => Promise<void>
      allowCamera?: () => Promise<boolean>
      pick: (kind: 'files' | 'folder' | 'file') => Promise<string[]>,
      path: (file: File) => string,
      reveal: (path: string) => Promise<void>
      saveText: (name: string, content: string) => Promise<string | null>
    }
  }
}

export async function api<T = Dict>(action: string, body: object = {}, signal?: AbortSignal): Promise<T> {
  let response: Response
  try {
    response = await fetch('/api/' + action, {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Forge-Language': document.documentElement.lang },
      body: JSON.stringify(body), signal, redirect: 'error', cache: 'no-store',
    })
  } catch (error) {
    if (signal?.aborted) throw error
    throw new Error('Локальный сервис не отвечает. Переподключаемся. Проверьте очередь перед повтором действия.')
  }
  const data = await response.json().catch(() => { throw new Error('Не удалось прочитать ответ локального сервиса.') })
  if (!response.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : 'Ошибка запроса (' + response.status + ')')
  return data
}

export const StudioContext = createContext<Studio | null>(null)
export function useStudio() {
  const context = useContext(StudioContext)
  if (!context) throw new Error('Не удалось подключить состояние студии.')
  return context
}

export const errorText = (error: unknown) => error instanceof Error ? error.message : 'Не удалось выполнить действие.'

// Start the next poll after the response to avoid stacking requests on a busy machine.
export function useQuery<T>(action: string, body: object | null, interval = 0, delay = 0) {
  const key = body === null ? null : JSON.stringify(body)
  const [result, setResult] = useState<{ key: string, action: string, value: T }>()
  const [error, setError] = useState('')
  const [version, setVersion] = useState(0)
  const reload = useCallback(() => setVersion(v => v + 1), [])
  // Refresh translated messages in place. Keep the last successful value so
  // changing UI language does not unmount editors or drop unsaved input.
  useEffect(()=>{
    if(!['estimate','language_profile','imaging_estimate','vision_estimate','hardware','pipeline_list','runtime_info','energy'].includes(action))return
    window.addEventListener('forge-language',reload)
    return ()=>window.removeEventListener('forge-language',reload)
  },[action,reload])
  useEffect(() => {
    setError('')
    if (!key) return
    const controller = new AbortController()
    const { signal } = controller
    let timer: number
    const update = async () => {
      try {
        const value = await api<T>(action, JSON.parse(key), signal)
        if (signal.aborted) return
        setResult({ key, action, value })
        setError('')
      } catch (e) {
        if (!signal.aborted) setError(errorText(e))
      }
      if (!signal.aborted && interval > 0) timer = window.setTimeout(update, interval)
    }
    timer = window.setTimeout(update, delay)
    return () => { clearTimeout(timer); controller.abort() }
  }, [key, action, interval, delay, version])
  const data = result?.key === key && result?.action === action ? result.value : undefined
  const previous = result?.action === action ? result.value : undefined
  return { data, previous, loading: key !== null && data === undefined && !error, error, reload }
}

export function useAction() {
  const { toast } = useStudio()
  const working = useRef(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const run = useCallback(async (fn: () => Promise<unknown>) => {
    if (working.current) return
    working.current = true
    setBusy(true)
    setError('')
    try {
      await fn()
    } catch (e) {
      setError(errorText(e))
      toast(errorText(e), 'error')
    } finally {
      working.current = false
      setBusy(false)
    }
  }, [toast])
  return { busy, run, error }
}

export const active = (job: Job) => job.status === 'running' || job.status === 'queued'
export const setupTarget = (job:Job): [PageId,string] => job.params.distill_id ? ['distill',job.params.distill_id] :
  [job.params.base ? 'tune' : 'create',job.id]
export const trained = (item: Item) => item.kind === 'model' && !item.meta.draft
export const byKind = (items: Item[], kind: ItemKind) => items.filter(item => item.kind === kind)
export const itemRoute: Record<ItemKind, PageId> = {
  vision_dataset: 'vision', vision_model: 'vision', imaging_dataset: 'imaging', imaging_model: 'imaging', imaging_result: 'imaging', imaging_encoder:'imaging',
  dataset: 'datasets', tokenizer: 'tokenizers', model: 'models', knowledge: 'knowledge',
  download: 'prepare', export: 'storage', recipe: 'create', suite: 'test',
}
export const statusText = {
  queued: 'В очереди', running: 'В работе', paused: 'На паузе', stopped: 'Остановлено',
  completed: 'Завершено', failed: 'Ошибка', interrupted: 'Прервано', unknown: 'Нет данных',
}
export const kindText: Record<string, string> = {
  vision_import: 'Импорт изображений', vision_train: 'Обучение распознаванию', vision_predict: 'Распознавание', vision_export: 'Экспорт распознавания',
  imaging_encoder_import:'Импорт текстового энкодера', imaging_import: 'Импорт для генерации', imaging_train: 'Обучение генератора', imaging_generate: 'Генерация изображений', imaging_export: 'Экспорт генератора',
  prepare: 'Обработка данных', revise: 'Редактирование', export_dataset: 'Экспорт данных', train_tokenizer: 'Создание токенизатора',
  import_tokenizer: 'Импорт токенизатора', export_tokenizer: 'Экспорт токенизатора', build_index: 'Индексация', download: 'Загрузка',
  train: 'Обучение', benchmark: 'Замер скорости', import_myai: 'Импорт MyAI', import_model: 'Импорт модели', export_model: 'Экспорт модели',
  generate: 'Генерация', diagnose: 'Диагностика', arena: 'Сравнение ответов', evaluate: 'Проверка модели',
  compare_logits: 'Сравнение логитов', assistant: 'Ответ помощника',
  distill_probe: 'Проверка учителя', distill_plan: 'План дистилляции', distill_generate: 'Ответы учителя',
  distill_judge: 'Проверка ответов', distill_pack: 'Сборка курса', distill_eval: 'Проверка ученика',
  distill_compare: 'Сопоставление моделей', distill_code: 'Проверка кода', distill_cache:'Подготовка распределений',
  synthesize: 'Синтетические данные', import_adapter: 'Подключение адаптера', distill: 'Дистилляция',
}

const formats = new Map<number, Intl.NumberFormat>()
window.addEventListener('forge-language', () => formats.clear())
export function num(value?: number | null, digits = 0) {
  if (value == null || !Number.isFinite(value)) return 'Нет данных'
  if (!formats.has(digits)) formats.set(digits, new Intl.NumberFormat(document.documentElement.lang === 'en' ? 'en-US' : 'ru-RU', { maximumFractionDigits: digits }))
  return formats.get(digits)!.format(value)
}
export function units(value: number | null | undefined, unit: string, digits = 0) {
  return value == null || !Number.isFinite(value) ? 'Нет данных' : num(value, digits) + (unit ? '\u00a0' + unit : '')
}
export function bytes(value?: number | null, digits = 1) {
  if (value == null || !Number.isFinite(value)) return 'Нет данных'
  const order = Math.max(0, Math.min(4, Math.floor(Math.log(Math.max(1, value)) / Math.log(1024))))
  return units(value / 1024 ** order, ['Б', 'КиБ', 'МиБ', 'ГиБ', 'ТиБ'][order], digits)
}
export function shortNum(value?: number | null) {
  if (value == null) return 'Нет данных'
  if (value >= 1e9) return units(value / 1e9, 'млрд', 2)
  if (value >= 1e6) return units(value / 1e6, 'млн', 2)
  return num(value)
}
export function duration(seconds?: number | null) {
  if (seconds == null || !Number.isFinite(seconds)) return 'Нет данных'
  if (seconds > 0 && seconds < 1) return units(Math.max(1, Math.round(seconds * 1000)), 'мс')
  const s = Math.max(0, Math.round(seconds))
  const h = Math.floor(s / 3600)
  const m = Math.floor(s / 60) % 60
  if (h >= 24) return Math.floor(h / 24) + ' д' + (h % 24 ? ' ' + h % 24 + ' ч' : '')
  if (h) return h + ' ч' + (m ? ' ' + m + ' мин' : '')
  if (m) return m + ' мин' + (s % 60 ? ' ' + s % 60 + ' с' : '')
  return s + ' с'
}
export function dateTime(value?: number | string | null, timeOnly = false) {
  if (value == null) return 'Нет данных'
  const date = new Date(typeof value === 'number' ? value * 1000 : value)
  if (Number.isNaN(date.getTime())) return 'Нет данных'
  return timeOnly ? date.toLocaleTimeString(document.documentElement.lang === 'en' ? 'en-US' : 'ru-RU') : date.toLocaleString(document.documentElement.lang === 'en' ? 'en-US' : 'ru-RU', { dateStyle: 'medium', timeStyle: 'short' })
}

export function deviceName(device?: string) {
  if (!device) return 'Нет данных'
  if (device === 'cpu') return 'CPU'
  return device.toUpperCase()
}

export async function exportText(name: string, value: string, type: string) {
  if (window.forge) return window.forge.saveText(name, value)
  const url = URL.createObjectURL(new Blob([value], { type }))
  const el = document.createElement('a')
  el.href = url
  el.download = name
  el.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  return name
}
