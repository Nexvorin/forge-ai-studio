import { useState } from 'react'
import { Cpu, Gpu } from 'lucide-react'
import { api, bytes, dateTime, units, useStudio, type GPU } from '../studio'
import { Button, Loading, Notice, Panel, Readings } from '../ui'
import { useDraft } from './useDraft'
import { CudaGuide } from './CudaGuide'

const modes = ['fp32', 'fp16', 'bf16'] as const
const status = {
  passed: 'Пройдено',
  unsupported: 'Операция недоступна',
  failed: 'Результат не совпал',
  memory: 'Не хватило памяти',
  skipped: 'Пропущено',
}
const errors = {
  identity: 'Не удалось подтвердить, что CUDA выбрала нужную карту. Вычисления отменены.',
  no_cuda: 'В этой среде PyTorch не удалось открыть CUDA. Выберите CPU или проверьте совместимость сборки и драйвера.',
  memory: 'Не хватило памяти для проверки. Освободите ресурсы и повторите попытку.',
  runtime: 'Среда PyTorch завершила проверку с ошибкой. Для обучения доступен CPU.',
}
type Report = {
  time: number
  duration: number
  name: string
  device: string
  driver: string | null
  version: string
  cuda_build: string | null
  cuda_available: boolean | null
  native_bf16: boolean | null
  compiled_arch: boolean | null
  capability: string | null
  peak_bytes: number | null
  modes: Record<typeof modes[number], keyof typeof status>
  error: keyof typeof errors | null
  recommendation: typeof modes[number] | null
}

function answer(value: boolean | null) {
  return value == null ? 'Нет данных' : value ? 'Да' : 'Нет'
}

function Results({ report }: { report: Report }) {
  const gpu = report.device !== 'cpu'
  const metadata: [string, string][] = [
    ['PyTorch', report.version],
    ['CUDA в сборке PyTorch', report.cuda_build || 'Только CPU'],
    ['Время с запуском процесса', units(report.duration, 'с', 2)],
  ]
  if (gpu) metadata.push(
    ['Драйвер NVIDIA', report.driver || 'Нет данных'],
    ['CUDA доступна', answer(report.cuda_available)],
    ['Compute Capability', report.capability || 'Нет данных'],
    ['Архитектура в сборке', answer(report.compiled_arch)],
    ['Аппаратная BF16 по данным PyTorch', answer(report.native_bf16)],
    ['Пик памяти тензоров', bytes(report.peak_bytes)],
  )
  return <div className="stack" data-testid="device-report">
    <hr/>
    <div className="row between">
      <h3>{report.name} · {gpu ? report.device : 'CPU'}</h3>
      <small>{dateTime(report.time)}</small>
    </div>
    {report.error && <Notice tone="warn">{errors[report.error]}</Notice>}
    <div className="grid2">
      <div className="stack tight">
        <h3>Вычисления и градиенты</h3>
        <Readings rows={modes.map(mode => [mode.toUpperCase(), status[report.modes[mode]]])}/>
        {report.recommendation
          ? <Notice tone="ok">Рекомендуем для обучения · {report.recommendation.toUpperCase()}</Notice>
          : <Notice tone="warn">Базовая проверка FP32 не пройдена. Подбор точности недоступен.</Notice>}
      </div>
      <div className="stack tight">
        <h3>Среда выполнения</h3>
        <Readings rows={metadata}/>
      </div>
    </div>
    <small>{gpu
      ? 'Пик учитывает тензоры PyTorch. Контекст CUDA и память других приложений в него не входят.'
      : 'CPU может выполнять FP16 и BF16 программно. Для обучения на CPU студия использует FP32.'}</small>
  </div>
}

export default function DeviceProbe({ gpu }: { gpu?: GPU }) {
  const { state } = useStudio()
  const [report, setReport] = useDraft<Report | null>('compatibility', null)
  const [running, setRunning] = useState('')
  const [error, setError] = useState('')
  const occupied = state.jobs.some(job => job.status === 'running') || state.external?.status === 'running'
  const disabled = occupied || !!running
  const blocked = gpu?.training_blocked || gpu?.blocked
  const gpuTarget = 'cuda:' + (gpu?.index ?? 0)
  async function check(device: string) {
    if (disabled) return
    setError('')
    setRunning(device)
    try {
      setReport(await api<Report>('device_probe', { device }))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason))
    } finally {
      setRunning('')
    }
  }
  return <Panel title="Проверка совместимости" className="stack" actions={<>
    <Button icon={Cpu} variant={gpu && !blocked ? 'default' : 'primary'} busy={running === 'cpu'}
      disabled={disabled} onClick={() => check('cpu')}>Проверить CPU</Button>
    {gpu && <Button icon={Gpu} variant={blocked ? 'default' : 'primary'} busy={running === gpuTarget}
      disabled={disabled || !!blocked} title={blocked || gpu.name} onClick={() => check(gpuTarget)}>
      Проверить GPU
    </Button>}
  </>}>
    <p className="secondary">PyTorch перемножит матрицы 32 × 32 и проверит градиенты в FP32, FP16 и BF16. Отдельный процесс работает до 30 секунд. Настройки компьютера сохранятся.</p>
    <small>Показания поступают от ОС и датчиков NVIDIA. Рекомендация по точности появится после проверки выбранного устройства.</small>
    <div className="row"><CudaGuide always/></div>
    <div aria-live="polite">
      {running ? <Loading text={running === 'cpu' ? 'Проверяем процессор' : 'Проверяем CUDA и выбранную видеокарту'}/>
        : error ? <Notice tone="error">{error}</Notice>
        : occupied ? <Notice tone="warn">Проверка доступна после завершения или паузы активных задач.</Notice>
        : report && <Results report={report}/>}
    </div>
  </Panel>
}
