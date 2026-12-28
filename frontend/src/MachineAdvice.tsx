import { Cpu, Settings2 } from 'lucide-react'
import { blocked } from './modelTools'
import { bytes, num, useStudio, type Dict, type Hardware } from './studio'
import { Button, Meter } from './ui'
import './machine.css'

export function recommendedThreads(hw:Hardware) {
  const logical=hw.cpu.threads || 1
  const physical=hw.cpu.cores || Math.ceil(logical/2)
  return Math.max(1,Math.min(4,logical,Math.floor(physical/2)))
}

export function MachineAdvice({apply}:{apply?:(device:string,threads:number)=>void}) {
  const {state,go}=useStudio()
  const {hardware:hw,settings}=state
  const threads=recommendedThreads(hw)
  const candidate=hw.gpus
    .filter(g=>!blocked('cuda:'+g.index,hw) && g.free!=null && g.free>0 &&
      (!settings.busy_guard || (g.util!=null && g.util<(settings.busy_threshold ?? 65))))
    .sort((a,b)=>(b.free||0)-(a.free||0))[0]
  const blockedAll=hw.gpus.length>0 && hw.gpus.every(g=>blocked('cuda:'+g.index,hw))
  return <section className="machine-advice">
    <div className="machine-spec">
      <Cpu/>
      <div><h2>Рекомендации для этого компьютера</h2>
        <small>{hw.cpu.name} · {num(hw.cpu.cores)} ядер · {bytes(hw.ram.free)} RAM свободно</small>
      </div>
    </div>
    <div className="machine-offer">
      <div>
        <h3>Первые эксперименты</h3>
        <p>CPU · потоков {threads}. Половина физических ядер, до четырёх потоков. Остальные ресурсы остаются для других программ.</p>
      </div>
      {apply ? <Button onClick={()=>apply('cpu',threads)}>Выбрать CPU</Button> :
        <Button icon={Settings2} onClick={()=>go('settings')}>Настроить</Button>}
    </div>
    <div className="machine-offer">
      {candidate ? <>
        <div>
          <h3>{candidate.name}</h3>
          <p>Свободно {bytes(candidate.free)} VRAM. Для моделей крупнее пробной выберите CUDA и измерьте скорость на своих данных.</p>
        </div>
        {apply && <Button onClick={()=>apply('cuda:'+candidate.index,threads)}>Выбрать CUDA {candidate.index}</Button>}
      </> : <div>
        <h3>Обучение на CPU</h3>
        <p>{blockedAll ? blocked('cuda:'+hw.gpus[0].index,hw) :
          hw.gpus.length ? 'Сейчас нет свободной видеокарты с доступными показаниями. Проверьте её загрузку.' :
            'Устройство CUDA не обнаружено. Попробуйте минимальную архитектуру и небольшой микропакет.'}</p>
      </div>}
    </div>
  </section>
}

export function Capacity({plan,limits}:{plan:Dict,limits?:Dict}) {
  const {state:{hardware,settings,root}}=useStudio()
  const gpu=hardware.gpus.find(g=>g.index===Number(plan.train.device.split(':')[1] || 0))
  const disk=hardware.disks.find(d=>root.toLowerCase().startsWith(d.path.toLowerCase()))
  const prefs={...settings,...limits}
  const gib=2**30
  const ram=Math.min(hardware.ram.free*.92,(prefs.ram_gb || Infinity)*gib)
  const vram=gpu?.free==null?null:Math.min(gpu.free,(prefs.vram_gb || Infinity)*gib)
  const free=disk?Math.max(0,disk.free-(prefs.disk_gb || 0)*gib):null
  const resources:[string,number,number|null][]=[['RAM',plan.ram_bytes,ram]]
  if (plan.vram_bytes) resources.push(['VRAM',plan.vram_bytes,vram])
  resources.push(['Диск',plan.disk_bytes,free])
  return <div className="capacity">
    <div className="split"><strong>Оценка ресурсов</strong><small>Нужно / доступно</small></div>
    {resources.map(([label,need,limit])=>{
      const ratio=limit && limit>0 ? need/limit : null
      const warn=limit!=null && need>limit
      return <div className="capacity-line" key={label}>
        <div className="split"><span>{label}</span><span><b className={warn?'warning':''}>{bytes(need)}</b> / {bytes(limit)}</span></div>
        <Meter label={label} value={ratio} tone={warn?'capacity-over':''}/>
      </div>
    })}
    <small>Доступно с учётом ограничений и резерва. Оценка для обучения не включает всю память Python и библиотек.</small>
  </div>
}
