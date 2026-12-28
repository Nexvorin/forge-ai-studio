import { useState } from 'react'
import { RefreshCw } from 'lucide-react'
import Chart from '../Chart'
import { bytes, dateTime, duration, num, units, useQuery, useStudio, type GPU, type Hardware } from '../studio'
import { Button, Empty, Loading, Notice, Page, Panel, Readings, TabBar } from '../ui'
import '../runs.css'
import { MachineAdvice } from '../MachineAdvice'
import DeviceProbe from '../reforge/DeviceProbe'

type Mode = 'util' | 'temperature' | 'power' | 'memory' | 'disk'
const scale = (n?: number | null) => n == null ? null : n / 2 ** 30
const rate = (n?: number | null) => n == null ? null : n / 2 ** 20
const speed = (n?: number | null) => n == null ? 'Нет данных' : bytes(n) + '/с'
type Period = { name:string, energy_kwh:number|null, cost:number|null, seconds:number, jobs:number, incomplete:boolean }
const profiles:Record<string,string> = {max:'Максимальная производительность',balanced:'Сбалансированный',quiet:'Тихий',eco:'Энергоэффективный',custom:'Пользовательский'}

function Energy() {
  const { state:{settings}, go } = useStudio()
  const { data,error,loading } = useQuery<{periods:Period[]}>('energy',{},30000)
  return <Panel title="Энергия и расходы" actions={<Button variant="ghost" className="link" onClick={() => go('settings')}>Настроить тариф</Button>}>
    <div className="stack">
      <p className="secondary">Измерено во время задач студии. Учитывается только мощность видеокарты. Периоды указаны по местному времени.</p>
      {loading && <Loading text="Собираем показания мощности"/>}
      {error && <Notice tone="error">{error}</Notice>}
      {data && <div className="table-wrap period-table" tabIndex={0} role="region" aria-label="Измерения по периодам">
        <table>
          <thead><tr><th>Период</th><th>Задачи</th><th>Время</th><th>Энергия GPU</th><th>Стоимость</th></tr></thead>
          <tbody>{data.periods.map(period => <tr key={period.name}>
            <td>{period.name}{period.incomplete && <small className="warning"> · неполные измерения</small>}</td>
            <td><span>Задачи</span>{num(period.jobs)}</td><td><span>Время</span>{duration(period.seconds)}</td>
            <td><span>Энергия GPU</span>{units(period.energy_kwh,'кВт·ч',5)}</td><td><span>Стоимость</span>{units(period.cost,'₽',3)}</td>
          </tr>)}</tbody>
        </table>
      </div>}
      <small>{settings.tariff == null ? 'Тариф не задан. Укажите стоимость киловатт-часа для расчёта в рублях.' :
        'Текущий тариф · ' + units(settings.tariff,'₽/кВт·ч',4)} При отсутствии измерений энергия неизвестна.</small>
    </div>
  </Panel>
}

function VideoCard({ gpu }: { gpu: GPU }) {
  const { state:{settings} } = useStudio()
  const threshold = Math.min(settings.gpu_temp || Infinity,gpu.slowdown_temp || Infinity)
  return <Panel title={gpu.name} className="gpu-card">
    {gpu.temp != null && gpu.temp >= threshold && <Notice tone="warn">Температура GPU достигла общего порога {units(threshold,'°C')}. Проверьте активные задачи и охлаждение.</Notice>}
    <div className="grid2">
      <Readings rows={[
          ['Номер карты в NVML', num(gpu.physical_index ?? gpu.index)],
          ['Номер в CUDA', gpu.cuda_index == null ? 'Недоступно' : 'cuda:' + gpu.cuda_index],
          ['Compute Capability · NVML', gpu.compute_capability || 'Нет данных'],
          ['Загрузка', units(gpu.util, '%')], ['Видеопамять', bytes(gpu.total)], ['Занято', bytes(gpu.used)], ['Свободно', bytes(gpu.free)],
        ['Ядро', units(gpu.clock, 'МГц')], ['Память', units(gpu.mem_clock, 'МГц')], ['Драйвер', gpu.driver],
      ]}/>
      <Readings rows={[
        ['Температура', units(gpu.temp, '°C')], ['Память', units(gpu.memory_temp, '°C')], ['Горячая точка', units(gpu.hotspot, '°C')],
        ['Мощность', units(gpu.power, 'Вт', 1)], ['Лимит', units(gpu.limit, 'Вт', 1)], ['Вентилятор', units(gpu.fan, '%')],
        ['Тепловое ограничение', gpu.throttle == null ? null : gpu.throttle ? <span className="warning">Активно</span> : 'Нет'],
        ['Порог снижения частоты', units(gpu.slowdown_temp, '°C')],
      ]}/>
    </div>
    <div className="stack tight process-list"><h3>Вычислительные процессы</h3>
      {!gpu.processes_known ? <small>Нет данных</small> : gpu.processes.length ? <div className="table-wrap">
        <table><thead><tr><th>Процесс</th><th>PID</th><th className="num">Видеопамять</th></tr></thead>
          <tbody>{gpu.processes.map(p => <tr key={p.pid}><td>{p.name}</td><td>{p.pid}</td><td className="num">{bytes(p.used)}</td></tr>)}</tbody>
        </table>
      </div> : <small>Вычислительные процессы не обнаружены</small>}
    </div>
  </Panel>
}

export default function HardwarePage() {
  const { state, go } = useStudio()
  const [seconds, setSeconds] = useState(300)
  const [mode, setMode] = useState<Mode>('util')
  const [selected, setSelected] = useState(0)
  const { data, loading, error, reload } = useQuery<{ current: Hardware, history: Hardware[] }>('hardware', { seconds }, 4500)
  const current = state.hardware
  const gpu = current.gpus.find(g => g.index === selected) || current.gpus[0]
  const readings = (data?.history || []).map(h => {
    const g = h.gpus.find(g => (g.physical_index ?? g.index) === (gpu?.physical_index ?? gpu?.index))
    return { time: h.time, cpu: h.cpu.util, gpu: g?.util, temp: g?.temp, power: g?.power,
      ram: scale(h.ram.used), vram: scale(g?.used), read: rate(h.read_bps), write: rate(h.write_bps) }
  })
  const options = {
    util: { series: [{ key: 'gpu', name: 'Видеокарта' }, { key: 'cpu', name: 'Процессор' }], unit: '%', fixed: [0,100] as [number,number] },
    temperature: { series: [{ key: 'temp', name: 'Температура GPU' }], unit: '°C' },
    power: { series: [{ key: 'power', name: 'Мощность GPU' }], unit: 'Вт' },
    memory: { series: [{ key: 'ram', name: 'Оперативная' }, { key: 'vram', name: 'Видео' }], unit: 'ГиБ' },
    disk: { series: [{ key: 'read', name: 'Чтение' }, { key: 'write', name: 'Запись' }], unit: 'МиБ/с' },
  }
  return <Page title="Оборудование" subtitle={'Последнее измерение · ' + dateTime(current.time, true)} actions={<>
    {current.gpus.length > 1 && <select className="run-select" aria-label="Видеокарта" value={gpu.index} onChange={e => setSelected(Number(e.target.value))}>{current.gpus.map(g => <option key={g.index} value={g.index}>{g.name}</option>)}</select>}
    <Button onClick={() => go('settings')}>Лимиты и тариф</Button><Button icon={RefreshCw} title="Обновить историю" onClick={reload}/>
  </>}>
    {(gpu?.training_blocked || gpu?.blocked || !gpu) && <Notice tone="warn">{gpu?.training_blocked || gpu?.blocked || current.gpu_blocked || 'Нет показаний NVIDIA. Обучение доступно на CPU.'}</Notice>}
    <DeviceProbe gpu={gpu}/>
    <Panel className="stack">
      <div className="split">
        <TabBar<Mode> value={mode} onChange={setMode} label="График датчиков"
          tabs={[['util','Загрузка'],['memory','Память'],['temperature','Температура'],['power','Мощность'],['disk','Диск']]}/>
        <select className="short-select" aria-label="Интервал показаний" value={seconds} onChange={e => setSeconds(+e.target.value)}>
          <option value={300}>5 минут</option><option value={900}>15 минут</option><option value={3600}>Час</option>
          <option value={21600}>6 часов</option><option value={86400}>Сутки</option>
        </select>
      </div>
      {error && <Notice tone="error">{error}</Notice>}
      {loading ? <Loading/> : <Chart key={mode + selected} title="Датчики" axis="time" data={readings} digits={2} controls {...options[mode]}/>}
    </Panel>
    <div className="grid2">
      {gpu ? <VideoCard gpu={gpu}/> : <Panel><Empty title="Нет показаний видеокарты">Проверьте доступность датчиков NVML.</Empty></Panel>}
      <Panel title={current.cpu.name} className="hardware-system">
        <Readings rows={[
          ['Загрузка CPU', units(current.cpu.util, '%', 1)], ['Ядра и потоки', num(current.cpu.cores) + ' / ' + num(current.cpu.threads)],
          ['Частота', units(current.cpu.mhz, 'МГц')], ['Температура', units(current.cpu.temp, '°C')],
        ]}/>
        <hr/><h3>Оперативная память</h3>
        <Readings rows={[
          ['Сейчас занято', bytes(current.ram.used) + ' / ' + bytes(current.ram.total)], ['Свободно', bytes(current.ram.free)],
          ['Пик с запуска сервиса', bytes(current.ram.peak)],
        ]}/>
        <hr/><h3>Накопители</h3>
        <Readings rows={[
          ...current.disks.map(disk => ['Свободно на ' + disk.path, bytes(disk.free) + ' / ' + bytes(disk.total)] as [string, string]),
          ['Чтение и запись', speed(current.read_bps) + ' · ' + speed(current.write_bps)],
          ['Записано по счётчику ОС', bytes(current.written)],
        ]}/>
        {!!current.cpu.processes?.length && <>
          <hr/><h3>Рабочие процессы студии</h3>
          <div className="table-wrap" role="region" tabIndex={0} aria-label="Рабочие процессы студии">
            <table><thead><tr><th>Имя</th><th>PID</th><th>CPU</th><th>Память</th></tr></thead>
              <tbody>{current.cpu.processes.map(p => <tr key={p.pid}>
                <td>{p.name}</td><td>{p.pid}</td><td>{units(p.util,'%',1)}</td><td>{bytes(p.ram)}</td>
              </tr>)}</tbody>
            </table>
          </div>
          <small>Доля CPU относительно всех логических процессоров.</small>
        </>}
      </Panel>
    </div>
    <Panel title={'Профиль работы · ' + (profiles[state.settings.profile] || 'Свой')}
      actions={<Button variant="ghost" className="link" onClick={() => go('settings')}>Изменить профиль</Button>}>
      <div className="grid2">
        <Readings rows={[
          ['Потоки CPU по умолчанию',num(state.settings.threads)],
          ['Порог занятости GPU',state.settings.busy_guard ? units(state.settings.busy_threshold,'%') : 'Отключён'],
        ]}/>
        <Readings rows={[
          ['Порог температуры GPU',state.settings.gpu_temp == null ? 'Автоматически' : units(state.settings.gpu_temp,'°C')],
          ['Энергия GPU на задачу',state.settings.energy_kwh == null ? 'Без лимита' : units(state.settings.energy_kwh,'кВт·ч',5)],
        ]}/>
      </div>
      <small>Общие условия запуска. Задача может иметь собственные ограничения. Студия не меняет частоты и скорость вентиляторов.</small>
    </Panel>
    <MachineAdvice/>
    <Energy/>
  </Page>
}
