import { ChartNoAxesCombined } from 'lucide-react'
import { bytes, dateTime, duration, num, shortNum, units, useStudio, type Dict, type Hardware, type Job } from './studio'
import { Notice, Readings } from './ui'
import type { SourceWeight } from './Mixture'
import { Capacity } from './MachineAdvice'

const GiB = 2 ** 30
export function cautions(plan: Dict, hardware: Hardware, limits: Dict, root: string) {
  const gpu = hardware.gpus.find(g => g.index === Number(plan.train.device.split(':')[1] || 0))
  const disk = hardware.disks.find(d => root.toLowerCase().startsWith(d.path.toLowerCase()))
  const flags: string[] = []
  if (plan.vram_bytes && plan.vram_bytes > Math.min(gpu?.free ?? 0, (limits.vram_gb || Infinity) * GiB)) flags.push('Расчётный пик выше доступной видеопамяти.')
  if (plan.ram_bytes > Math.min(hardware.ram.free * .92, (limits.ram_gb || Infinity) * GiB)) flags.push('Недостаточно свободной оперативной памяти.')
  if (disk && plan.disk_bytes + (limits.disk_gb || 0) * GiB > disk.free) flags.push('Недостаточно места для контрольных точек и резерва.')
  return flags
}

export function findBenchmark(jobs: Job[], plan: Dict, sources: SourceWeight[], tokenizer: string, base?: string) {
  const keys = ['device','threads','accumulation','precision','mode','gradient_checkpointing','optimizer','sequence_length','prefetch','rank','targets','train_layers','whole_examples']
  return jobs.find(job => job.kind === 'benchmark' && !job.params.distill_id && job.status === 'completed' && job.result.tps > 0 && job.params.tokenizer === tokenizer &&
    (job.params.base || '') === (base || '') && job.result.batch_size === plan.train.batch_size &&
    Boolean(job.params.train?.qlora) === Boolean(plan.train.qlora) &&
    job.params.sources?.length === sources.filter(s => s.weight > 0).length && sources.filter(s => s.weight > 0).every((s,i) => s.id === job.params.sources[i].id && s.weight === job.params.sources[i].weight) &&
    Object.keys(plan.config).every(k => job.params.config?.[k] === plan.config[k]) &&
    keys.every(k => JSON.stringify(job.params.train?.[k]) === JSON.stringify(plan.train[k])))
}

export function PlanReadings({ plan, measured, limits }: { plan: Dict, measured?: Job, limits?:Dict }) {
  const { state } = useStudio()
  const bench = measured?.result
  const seconds = bench?.tps ? plan.total_tokens / bench.tps : 0
  const time = plan.train.max_seconds
  const energy = bench?.power && seconds ? bench.power * (time ? Math.min(time, seconds) : seconds) / 3.6e6 : null
  return <>
    <div className="parameter-count"><span>Параметров</span><strong>{num(plan.parameters)}</strong>
      {plan.parameters !== plan.trainable && <small>Обучаются {num(plan.trainable)}</small>}
    </div>
    <Readings rows={[
      ['Токенов за шаг', num(plan.tokens_per_step)], ['До лимита шагов и токенов', shortNum(plan.total_tokens)],
      ['Одна точка', bytes(plan.checkpoint_bytes)],
    ]}/>
    <Capacity plan={plan} limits={limits}/>
    {plan.nf4 && <div className="stack tight"><h3>Замороженные матрицы NF4</h3>
      <Readings rows={[
        ['Матриц',num(plan.nf4.matrices)], ['До сжатия',bytes(plan.nf4.original_bytes)],
        ['В памяти',bytes(plan.nf4.packed_bytes)], ['Временная матрица',bytes(plan.nf4.temporary_bytes)],
      ]}/>
    </div>}
    <details className="fold"><summary>Как распределится память</summary><Readings rows={[
      ['Веса', bytes(plan.weights_bytes)], ['Градиенты', bytes(plan.gradients_bytes)],
      ['Оптимизатор', bytes(plan.optimizer_bytes)], ['Активации', bytes(plan.activations_bytes)],
      ['Буферы', bytes(plan.buffers_bytes)], ['Резерв CUDA', bytes(plan.reserve_bytes)],
    ]}/></details>
    {bench && measured ? <div className="stack tight bench-result">
      <div className="row"><ChartNoAxesCombined/><strong>Результат замера</strong></div>
      <Readings rows={[
        ['Скорость', units(bench.tps, 'ток/с')], ['Шагов в секунду', num(bench.steps_per_second, 2)],
        ['Один шаг', units(bench.step_ms, 'мс', 3)], ['Данные', units(bench.data_ms, 'мс', 3)],
        ['Сохранение', units(bench.save_seconds, 'с', 3)], ['RAM процесса', bytes(bench.process_ram)],
        ...(bench.nf4_weights_bytes ? [['Веса в памяти',bytes(bench.resident_weights_bytes)], ['Из них NF4',bytes(bench.nf4_weights_bytes)]] as [string,string][] : []),
        ...(bench.peak_vram_bytes != null ? [['Пик VRAM', bytes(bench.peak_vram_bytes)] as [string,string]] : []),
        ...(bench.energy_kwh != null ? [['Энергия GPU', units(bench.energy_kwh, 'кВт·ч', 6)] as [string,string]] : []),
      ]}/>
      <strong>Ориентир · {duration(seconds * .8)} — {duration(seconds * 1.25)}</strong>
      <small>Объём токенов, делённый на измеренную скорость. Диапазон 80–125 % даёт запас на колебания. Время проверок и записи учитывайте отдельно.</small>
      {time > 0 && <small>Лимит {duration(time)} · за это время примерно {shortNum(Math.min(bench.tps * time, plan.total_tokens))} токенов до вычета накладных расходов.</small>}
      {energy != null && <small>GPU при мощности последнего замера · {units(energy, 'кВт·ч', 4)}{state.settings.tariff != null && ' · ' + units(energy * state.settings.tariff, '₽', 3)}</small>}
      <small>{dateTime(measured.ended)} · {num(bench.steps)} измеренных шагов</small>
    </div> : <small>Для оценки времени выполните замер скорости на этой конфигурации. Объёмы памяти рассчитаны приближённо.</small>}
    {(plan.warnings || []).map((message: string) => <Notice key={message} tone="warn">{message}</Notice>)}
  </>
}
