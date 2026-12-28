import { useState } from 'react'
import { ArrowRight, GitBranch, MessageSquare, Plus, Save } from 'lucide-react'
import { bytes, num, shortNum, useStudio } from '../studio'
import { Button, Empty, Loading, Notice, Page, Panel, Readings, Reveal } from '../ui'
import { availableRuns, nativeRun, NoTraining, Report, RunChart, runKey, RunSummary, runTitle, TrainingDetails, useHistory } from '../runs'

export default function Train() {
  const { state, target, go } = useStudio()
  const candidates = availableRuns(state.jobs, state.external)
  const run = candidates.find(row => runKey(row) === target) || candidates[0]
  const { data, error, loading } = useHistory(run, 3200)
  const [reversed, setReversed] = useState(localStorage.getItem('forge-readings-left') === 'yes')
  const metrics = data?.metrics || (run && !nativeRun(run) ? run.history : [])
  const actions = <>
    {run && <select className="run-select" aria-label="Выберите эксперимент" value={runKey(run)} onChange={e => go('train', e.target.value)}>
      {candidates.map(item => <option key={runKey(item)} value={runKey(item)}>{runTitle(item)}</option>)}
    </select>}
    <Button icon={Plus} variant="primary" onClick={() => go('create')}>Новый запуск</Button>
  </>
  if (!run) return <Page title="Обучение" actions={actions}><Panel><NoTraining/></Panel></Page>
  const job = nativeRun(run) ? run : null
  const model = job && state.items.find(item => item.kind === 'model' && item.meta.job_id === job.id && !item.meta.draft)
  const charts = <Panel className="stack">
    <RunSummary run={run} details/>
    <hr/>
    {loading && !metrics.length ? <Loading/> : <RunChart key={runKey(run)} run={run} rows={metrics} detailed/>}
  </Panel>
  const detail = <Panel title="Показатели" actions={<Button variant="ghost" className="slim" title="Поменять панели местами"
    onClick={() => { setReversed(!reversed); localStorage.setItem('forge-readings-left', reversed ? 'no' : 'yes') }}>{reversed ? 'Справа' : 'Слева'}</Button>}>
    <TrainingDetails run={run} rows={metrics}/>
  </Panel>
  return <Page title="Обучение" className="training" actions={actions}>
    {!job && <Notice>Forge читает журнал внешнего процесса MyAI. Управление доступно только для запусков студии.</Notice>}
    {job?.error && <Notice tone="error">{job.error}</Notice>}
    {job?.status === 'paused' && <Notice tone="warn">Обучение приостановлено. {job.result?.reason || 'Вернитесь к нему кнопкой «Продолжить».'}</Notice>}
    {job && job.status !== 'completed' && job.stage && job.latest?.loss == null && <Notice>{job.stage}</Notice>}
    {error && <Notice tone="error">{error}</Notice>}
    {data?.warnings?.slice(-3).map((message, i) => <Notice key={i} tone="warn">{message}</Notice>)}
    <div className={'columns train-main' + (reversed ? ' readings-left' : '')}>
      {reversed ? detail : charts}{reversed ? charts : detail}
    </div>
    <Panel title={job ? 'Контрольные точки' : 'Веса MyAI'} actions={<>
      {job && <Button variant="ghost" icon={GitBranch} onClick={() => go('evolution', job.id)}>Эволюция</Button>}
      <Report key={runKey(run)} id={runKey(run)}/>
    </>}>
      {!nativeRun(run) ? <div className="grid2">
        <p className="secondary">Для чата и дообучения импортируйте отдельную копию весов вместе со словарём. Исходный каталог сохранится.</p>
        <div className="stack tight"><p className="mono muted">{run.path}</p><div className="row">
          {run.available && <Button onClick={() => go('models', 'myai')}>Импортировать копию<ArrowRight/></Button>}<Reveal path={run.path}/>
        </div></div>
      </div> : data?.checkpoints?.length ? <div className="table-wrap"><table>
        <thead><tr><th>Шаг</th><th>Версия</th><th>Токены</th><th>Ошибка</th><th>Проверка</th><th>Действия</th></tr></thead>
        <tbody>{data.checkpoints.map(cp => <tr key={cp.name}>
          <td className="mono">{num(cp.step)}</td>
          <td>{[cp.last && 'Последняя', cp.best && 'Лучшая'].filter(Boolean).join(' · ') || 'Промежуточная'}</td>
          <td title={num(cp.tokens)}>{shortNum(cp.tokens)}</td><td>{num(cp.metrics?.loss, 4)}</td><td>{num(cp.metrics?.val_loss, 4)}</td>
          <td><div className="row">{model && <>
            <Button variant="ghost" icon={MessageSquare} className="slim" title="Открыть в чате" onClick={() => go('chat', model.id + '/' + cp.name)}/>
            <Button variant="ghost" icon={GitBranch} className="slim" title="Создать ветку обучения" onClick={() => go('tune', model.id + '/' + cp.name)}/>
          </>}<Reveal path={cp.path}/></div></td>
        </tr>)}</tbody>
      </table></div> : <Empty title="Нет сохранённых точек" icon={Save}>Точки появятся после автосохранения или ручной записи.</Empty>}
    </Panel>
    {job && <div className="split">
      <small>{job.latest?.step_tokens != null ? 'Токенов на последнем шаге · ' + num(job.latest.step_tokens) :
        'Позиций на шаг · ' + num(job.params.train?.batch_size * job.params.train?.accumulation * (job.params.train?.sequence_length || job.params.config?.context) * (job.params.train?.objective === 'dpo' ? 2 : 1))}
        {job.latest?.peak_vram_bytes != null && ' · Пик видеопамяти ' + bytes(job.latest.peak_vram_bytes)}</small>
      <Button variant="ghost" onClick={() => go('experiments', job.id)}>Карточка эксперимента<ArrowRight/></Button>
    </div>}
  </Page>
}
