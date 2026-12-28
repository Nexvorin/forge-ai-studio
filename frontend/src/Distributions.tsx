import { useMemo, useState } from 'react'
import { ChartNoAxesCombined } from 'lucide-react'
import { active, num, useAction, useQuery, useStudio, type Job } from './studio'
import { Button, Field, JobProgress, Loading, Notice } from './ui'
import { mutableModel } from './modelTools'
import './probability.css'

type Row = { id: number, piece: string, rank: number, logit: number, probability: number }
type Distribution = { rows: Row[], entropy: number, vocab_size: number, input_ids: number[], tokenizer_hash: string, logits: number[] | null }
type Comparison = {
  teacher: Distribution, student: Distribution, aligned: boolean, warning: string | null,
  temperature: number, kl: number | null, differences: { id: number, piece: string, teacher: number, student: number, delta: number }[]
}

function calculate(raw: Distribution, temperature: number) {
  const logits = raw.logits
  if (!logits?.length) return { ...raw, logp: null }
  let max = -Infinity
  for (const z of logits) max = Math.max(max, z)
  const relative = logits.map(z => (z - max) / temperature)
  const normal = Math.log(relative.reduce((sum, z) => sum + Math.exp(z), 0))
  const logp = relative.map(z => z - normal)
  return {
    ...raw, logp,
    rows: raw.rows.map(row => ({ ...row, probability: Math.exp(logp[row.id]) })),
    entropy: logp.reduce((sum, p) => sum - Math.exp(p) * p, 0),
  }
}

function Histogram({ side, data, label }: { side: 'teacher' | 'student', data: Distribution, label: string }) {
  return <section className={'probabilities ' + side}>
    <h3>{label}</h3>
    <small>{num(data.vocab_size)} в словаре · энтропия {num(data.entropy, 5)} нат</small>
    <div className="prob-rows">
      {data.rows.map(row => <div key={row.id} title={'ID ' + row.id + ' · логит ' + num(row.logit, 6)}>
        <code className="truncate">{JSON.stringify(row.piece)}</code>
        <span className="prob-track"><i style={{ transform: 'scaleX(' + row.probability + ')' }}/></span>
        <span>{num(row.probability * 100, 4)} %</span>
      </div>)}
    </div>
    <details><summary>Входные токены и логиты</summary>
      <p className="mono small">{data.input_ids.join(' ')}</p>
      <div className="table-wrap"><table><thead><tr><th>ID</th><th>Токен</th><th className="num">Логит</th></tr></thead>
        <tbody>{data.rows.map(r => <tr key={r.id}><td>{r.id}</td><td><code>{JSON.stringify(r.piece)}</code></td><td className="num">{num(r.logit, 6)}</td></tr>)}</tbody>
      </table></div>
    </details>
  </section>
}

function View({ raw, teacher, student }: { raw: Comparison, teacher: string, student: string }) {
  const [temperature, setTemperature] = useState(raw.temperature)
  const live = Boolean(raw.teacher.logits?.length && raw.student.logits?.length)
  const { a, b, divergence } = useMemo(() => {
    const a = calculate(raw.teacher, temperature), b = calculate(raw.student, temperature)
    let divergence = raw.kl
    if (raw.aligned && a.logp && b.logp && a.logp.length === b.logp.length) {
      const student = b.logp
      divergence = Math.max(0, a.logp.reduce((sum, p, i) => sum + Math.exp(p) * (p - student[i]), 0))
    }
    return { a, b, divergence }
  }, [raw, temperature])
  return <div className="stack">
    {raw.warning && <Notice tone="warn">{raw.warning}</Notice>}
    {live ? <Field label={'Температура · ' + num(temperature, 2)} hint="Вероятности пересчитываются по полным логитам. При низкой температуре распределение острее.">
      <input type="range" min={.1} max={5} step={.1} value={temperature} onChange={e => setTemperature(+e.target.value)}/>
    </Field> : <small>Полные логиты недоступны. Показан серверный расчёт при температуре {num(raw.temperature, 2)}.</small>}
    <div className="grid2"><Histogram side="teacher" data={a} label={teacher}/><Histogram side="student" data={b} label={student}/></div>
    {raw.aligned && divergence != null ? <>
      <div className="split"><strong>Расхождение KL от первой модели ко второй</strong><span className="mono">{num(divergence, 8)} нат</span></div>
      <small>Сумма P₁(t) × ln(P₁(t) / P₂(t)) по всем токенам. Меньшее значение означает более близкие вероятности в этой позиции.</small>
      {raw.differences?.length > 0 && <details><summary>Разности вероятностей для выбранных токенов</summary>
        <div className="table-wrap"><table><thead><tr><th>Токен</th><th>Первая</th><th>Вторая</th><th>Разница, п. п.</th></tr></thead>
          <tbody>{raw.differences.map(row => {
            const first = a.logp ? Math.exp(a.logp[row.id]) : row.teacher
            const second = b.logp ? Math.exp(b.logp[row.id]) : row.student
            return <tr key={row.id}><td><code>{row.piece}</code></td><td>{num(first * 100, 4)} %</td>
              <td>{num(second * 100, 4)} %</td><td>{num((first - second) * 100, 4)}</td></tr>
          })}</tbody>
        </table></div>
      </details>}
    </> : <Notice>Входные токены или словари различаются. Сопоставлять логиты по ID нельзя. Для обучения подойдёт дистилляция по текстам ответов.</Notice>}
    <small>Первые варианты следующего токена одного запроса. Вероятности считаются до отсечения редких вариантов.</small>
  </div>
}

export default function Distributions({ teacher, student, teacherCheckpoint = 'last', studentCheckpoint = 'last', initial }: {
  teacher: string, student: string, teacherCheckpoint?: string, studentCheckpoint?: string, initial?: Job
}) {
  const { state, submit } = useStudio()
  const first = state.items.find(i => i.id === teacher && mutableModel(i))
  const second = state.items.find(i => i.id === student && mutableModel(i))
  const [prompt, setPrompt] = useState(initial?.params.prompt || '')
  const [top, setTop] = useState(initial?.params.options?.top_k || 10)
  const { run, busy, error } = useAction()
  const params = { teacher, student, teacher_checkpoint: teacherCheckpoint, student_checkpoint: studentCheckpoint, prompt,
    options: { device: 'cpu', threads: 1, temperature: 1, top_k: top, chat: false } }
  const [request, setRequest] = useState<{ job: string, params: string } | undefined>(() =>
    initial ? { job:initial.id, params:JSON.stringify(params) } : undefined)
  const job = state.jobs.find(j => j.id === request?.job)
  const current = request && JSON.stringify(params) === request.params
  const result = useQuery<Job>('job', current && job?.status === 'completed' ? { id: job.id } : null)
  if (!first || !second) return <Notice>Для сопоставления логитов нужны две локальные версии модели с прямым доступом к весам. GGUF и внешние серверы здесь недоступны.</Notice>
  return <div className="stack">
    <Field label="Текст для продолжения" hint="Последняя позиция, без шаблона чата. Обе модели будут обработаны на CPU.">
      <textarea value={prompt} rows={3} onChange={e => setPrompt(e.target.value)} maxLength={4096}/>
    </Field>
    <div className="split">
      <select className="short-select" value={top} aria-label="Варианты следующего токена" onChange={e => setTop(+e.target.value)}>
        {[5,10,20].map(k => <option key={k} value={k}>{k} вариантов</option>)}
      </select>
      <Button variant="primary" icon={ChartNoAxesCombined} disabled={!prompt.trim() || (job && active(job))} busy={busy}
        onClick={() => run(async () => {
          const task = await submit('compare_logits', 'Сравнение логитов', params)
          setRequest({ job: task.id, params: JSON.stringify(params) })
        })}>Сравнить вероятности</Button>
    </div>
    {job && <JobProgress id={job.id}/>}
    {(error || result.error) && <Notice tone="error">{error || result.error}</Notice>}
    {result.loading && <Loading/>}
    {result.data && <View key={job!.id} raw={result.data.result as Comparison} teacher={first.name} student={second.name}/>}
  </div>
}
