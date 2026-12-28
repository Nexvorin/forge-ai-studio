import { useState } from 'react'
import { Pencil, Star } from 'lucide-react'
import { api, num, useAction, useQuery, useStudio, type Dict, type Hardware, type History, type Item, type Job } from './studio'
import { Button, EditDetails, Field, Notice, NumberField } from './ui'
import { CudaGuide } from './reforge/CudaGuide'

export const mutableModel = (item: Item) => item.kind === 'model' && !item.meta.draft && !item.meta.inference_only
export const hasAdapter = (model?: Item) => Boolean(model?.meta.adapter || model?.meta.train?.mode?.startsWith('lora'))
export const eligible = (item: Item) => item.kind === 'dataset' && item.meta.train > 0 && !item.meta.review_required

export function blocked(device: string, hardware: Hardware) {
  if (device === 'cpu') return null
  const gpu = hardware.gpus.find(g => g.index === Number(device.split(':')[1] || '0'))
  if (!gpu) return 'Видеокарта недоступна. Выберите CPU.'
  return gpu.training_blocked || (gpu.blocked === undefined ? hardware.gpu_blocked : gpu.blocked)
}

export function DeviceField({ value, onChange, cpuOnly = false, hint }: {
  value: string, onChange: (device: string) => void, cpuOnly?: boolean, hint?: string
}) {
  const { state } = useStudio()
  const { hardware } = state
  const reason = blocked(value, hardware)
  const unavailable = hardware.gpus.length && hardware.gpus.every(g=>blocked('cuda:'+g.index,hardware)) ?
    blocked('cuda:'+hardware.gpus[0].index,hardware) : undefined
  const field = <Field label="Устройство" hint={reason || hint || (!cpuOnly && (unavailable || hardware.gpu_blocked)) || undefined}>
    <select value={value} onChange={e => onChange(e.target.value)} disabled={cpuOnly}>
      <option value="cpu">CPU</option>
      {value!=='cpu' && !hardware.gpus.some(g=>value==='cuda:'+g.index) && <option value={value} disabled>{value} · недоступно</option>}
      {hardware.gpus.map(g => <option key={g.index} disabled={Boolean(blocked('cuda:' + g.index, hardware))} value={'cuda:' + g.index}>CUDA {g.index} · {g.name}</option>)}
    </select>
  </Field>
  return !cpuOnly && hardware.cpu_only && hardware.gpus.length
    ? <div className="stack tight">{field}<CudaGuide/></div> : field
}

export function CheckpointField({ model, value, onChange, label = 'Контрольная точка', disabled = false }: {
  model?: Item, value: string, onChange: (value: string) => void, label?: string, disabled?:boolean
}) {
  const { state } = useStudio()
  const id = model?.meta.job_id
  const training = id && state.jobs.some(job => job.id === id && job.status === 'running')
  const { data, error } = useQuery<History>('history', id ? { id, limit: 2 } : null, training ? 5000 : 0)
  if (!id) return null
  return <div className="stack tight">
    <Field label={label}>
      <select value={value} disabled={disabled} onChange={e => onChange(e.target.value)}>
        <option value="last">Последняя</option>
        {data?.checkpoints.some(c => c.best) && <option value="best">Лучшая по проверке</option>}
        {data?.checkpoints.map(c => <option key={c.name} value={c.name}>Шаг {num(c.step)}{c.best ? ' · лучшая' : ''}{c.last ? ' · последняя' : ''}</option>)}
      </select>
    </Field>
    {error && <Notice tone="error">{error}</Notice>}
    {data && !['last', 'best'].includes(value) && !data.checkpoints.some(c => c.name === value) && <Notice tone="warn">Эта версия недоступна. Выберите другую точку.</Notice>}
  </div>
}

export function RecordActions({ record }: { record: Item | Job }) {
  const { refresh } = useStudio()
  const [editing, setEditing] = useState(false)
  const { run, busy } = useAction()
  return <>
    <Button className={record.favorite ? 'is-active' : ''} variant="ghost" icon={Star} title={record.favorite ? 'Убрать из избранного' : 'В избранное'} busy={busy} onClick={() => run(async () => {
      await api('update', { id: record.id, favorite: !record.favorite })
      await refresh()
    })}/>
    <Button variant="ghost" icon={Pencil} title="Изменить название и заметки" onClick={() => setEditing(true)}/>
    {editing && <EditDetails record={record} onClose={() => setEditing(false)}/>}
  </>
}

export function NumericOptions({ values, onChange, fields, cols = 2 }: {
  values: Dict, onChange: (key: string, value: number) => void,
  fields: [string, string, number, number, string?, (number | 'any')?][], cols?: 2 | 3
}) {
  return <div className={'grid' + cols}>{fields.map(([key, label, min, max, hint, step]) =>
    <NumberField label={label} hint={hint} key={key} min={min} max={max} step={step ?? 1}
      value={values[key]} onChange={n => onChange(key, n)}/>)}
  </div>
}
