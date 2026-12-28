import { useEffect, useState } from 'react'
import { ChevronRight, GitBranch, GraduationCap, Plus, Save } from 'lucide-react'
import { active, api, useAction, useQuery, useStudio, type Dict } from '../studio'
import { Button, Empty, JobProgress, Loading, Notice, Page } from '../ui'
import { JobControls } from '../runs'
import { LabContext, profiles, setup, tabs, tabLabels, type Tab } from './distill/lab'
import { Overview, Student, Curriculum, Options } from './distill/Program'
import Teachers from './distill/Teachers'
import { Generate, Training } from './distill/Process'
import Review from './distill/Review'
import { Compare, Diagnose, History } from './distill/Results'
import './distill/distill.css'

export default function Distill() {
  const { state, target, submit, refresh, toast } = useStudio()
  const list = useQuery<Dict>('distill_list', {})
  const connections = useQuery<Dict>('teacher_list', {})
  const studies: Dict[] = list.data?.studies || []
  const teacherList: Dict[] = connections.data?.teachers || []
  const installation = connections.data?.installation || {}
  const fromModel = state.items.find(i => i.id === target && i.kind === 'model')
  const [selected, setSelected] = useState<string>()
  const id = selected ?? (fromModel ? '' : studies.find(x => x.id === target)?.id || studies[0]?.id || '')
  const status = useQuery<Dict>('distill_status', id ? { study: id } : null, 3000)
  const study = status.data?.study
  const jobs = id ? state.jobs.filter(j => j.params.study === id || j.params.distill_id === id) : []
  const current = jobs.find(active)
  const [tab, show] = useState<Tab>('overview')
  const [draft, setDraft] = useState<Dict>(() => setup(0, fromModel?.meta.inference_only ? '' : fromModel?.id))
  const { busy, run: task, error } = useAction()
  const params: Dict = study?.params || draft
  const student = state.items.find(i => i.id === params.student)
  const activeTeacher = study ? params.teachers[0] : teacherList.find(t => t.id === draft.teachers[0])
  const requirements = [
    !activeTeacher && 'Выберите профиль учителя',
    !student && 'Выберите модель-ученика с весами',
    !draft.license_confirmed && 'Подтвердите условия использования на вкладке «Обзор»',
  ].filter(Boolean)
  const reload = () => { list.reload(); connections.reload(); status.reload(); void refresh() }
  const probe = state.jobs.find(j => j.kind === 'distill_probe')
  const last = jobs[0]
  const refreshTeachers = connections.reload
  const refreshStats = status.reload
  useEffect(() => { if (probe?.status === 'completed') refreshTeachers() }, [probe?.status, probe?.id, refreshTeachers])
  useEffect(() => { if (last && !active(last)) refreshStats() }, [last?.status, last?.id, refreshStats])

  function update(patch: Dict) { setDraft(p => ({ ...p, ...patch })) }
  function fresh(index: number) {
    const myai = state.items.find(i => i.kind === 'model' && i.meta.origin === 'myai' && !i.meta.job_id && !i.meta.snapshot)
    const preferred = teacherList.find(t => t.backend === 'api')
    const teacher = index === 6 ? preferred?.id : (activeTeacher?.id || teacherList[0]?.id)
    setDraft(setup(index, index === 6 ? myai?.id : student?.id, teacher))
    setSelected('')
    show('overview')
  }
  function fork(changes: Dict = {}) {
    if (!study) return
    const { fixed, ...p } = study.params
    setDraft({ ...p, teachers: p.teachers.map((t:Dict)=> t.id), judge:p.judge?.id || '', fixed,
      parent:study.id, name:study.name.split(' · v')[0] + ' · v' + (study.version + 1),
      license_confirmed:false, test_count:study.tests, final_count:study.final, ...changes })
    setSelected('')
    show('program')
  }
  function select(key:string) { setSelected(key); show('overview'); list.reload() }
  function save() {
    task(async () => {
      const created = await api('distill_create', draft)
      select(created.id)
      reload()
      toast('Программа сохранена. Загрузка моделей начнётся после запуска.', 'ok')
    })
  }
  function launch(kind:string, name:string, params:Dict = {}) {
    const teachers = ['distill_generate','distill_compare','distill_plan'].includes(kind)
      ? study?.params.teachers : kind==='distill_judge' ? [study?.params.judge] : []
    if (teachers?.some((t?:Dict)=>t?.backend==='strata')) {
      toast('Выберите профиль работающего локального сервера в новой версии программы.', 'error')
      return
    }
    task(async () => {
      await submit(kind, name, { ...(kind !== 'distill_probe' ? {study:id} : {}), ...params, allow_strata:false })
      reload()
    })
  }
  const chooseTeacher = (key:string) => {
    update({ teachers:key ? [key, ...draft.teachers.slice(1).filter((v:string)=>v !== key)] : [] })
  }
  const available = ['overview','program','teachers','students','options','history'].includes(tab)
  const pages = { overview:Overview,program:Curriculum,teachers:Teachers,students:Student,generate:Generate,
    review:Review,train:Training,compare:Compare,diagnose:Diagnose,options:Options,history:History }
  const Content = pages[tab]
  const issue = error || status.error || list.error || connections.error
  return <LabContext.Provider value={{tab,show,study,draft,update,fresh,fork,select,save,activeTeacher,teacherList,installation,
      student,stats:status.data?.stats || {},usage:status.data?.usage || {},studies,choices:list.data || {},jobs,current,
      launch,reload,busy,task,chooseTeacher}}>
    <Page title="Дистилляция" className="distill" actions={<>
      {studies.length > 0 && <select aria-label="Эксперимент дистилляции" className="ds-picker" value={id}
        onChange={e=> select(e.target.value)}>
        <option value="">Новый эксперимент</option>
        {studies.map(s => <option key={s.id} value={s.id}>{s.name} · v{s.version}</option>)}
      </select>}
      {study && <Button icon={GitBranch} onClick={()=>fork()}>Новая версия</Button>}
      {study ? <Button icon={Plus} onClick={()=>fresh(0)}>Создать</Button> :
        <Button icon={Save} variant="primary" onClick={save} busy={busy} disabled={!!requirements.length}
          aria-describedby={requirements.length ? 'program-required' : undefined} title={requirements.join('. ')}>Сохранить программу</Button>}
    </>}>
      <div className="ds-nav" role="group" aria-label="Разделы дистилляции">
        {tabs.map(name => <button key={name} type="button" onClick={()=>show(name)} aria-pressed={tab===name}>
          {tabLabels[name]}{name==='review' && status.data?.stats?.pending > 0 && <span>{status.data?.stats.pending}</span>}
        </button>)}
      </div>
      {issue && <Notice tone="error">{issue}</Notice>}
      {!study && !id && !!requirements.length && <div id="program-required" className="program-required">
        <strong>До сохранения программы</strong>
        {!activeTeacher && <button type="button" className="text-link" onClick={()=>show(teacherList.length ? 'overview' : 'teachers')}>Выберите профиль учителя</button>}
        {!student && <button type="button" className="text-link" onClick={()=>show('students')}>Выберите модель-ученика с весами</button>}
        {!draft.license_confirmed && <button type="button" className="text-link" onClick={()=>{
          show('overview')
          requestAnimationFrame(()=>document.querySelector<HTMLInputElement>('.distill-confirm input')?.focus())
        }}>Подтвердите условия использования на вкладке «Обзор»</button>}
      </div>}
      {list.loading || connections.loading || (id && !study && !status.error) ? <Loading/> : <>
        {current && <div className="ds-active"><JobProgress id={current.id}/><JobControls job={current}/></div>}
        {!current && last && ['paused','failed','stopped','interrupted'].includes(last.status) &&
          <div className="ds-active"><div><JobProgress id={last.id}/>{last.result.reason && <Notice tone="warn">{last.result.reason}</Notice>}</div>
            <div className="row"><JobControls job={last}/>
              {last.status==='stopped' && last.kind.startsWith('distill_') && !last.result.reason &&
                <Button onClick={()=>task(async()=>{await api('control',{id:last.id, action:'resume'}); reload()})}>Продолжить</Button>}
            </div>
          </div>}
        {!study && !available ? <Empty icon={GraduationCap} title="Сначала сохраните программу"
          actions={<Button onClick={()=>show('overview')}>К выбору моделей<ChevronRight/></Button>}>
          Выберите учителя и ученика, опишите навык и подтвердите условия использования материалов.
        </Empty> : <Content key={id || 'draft'}/>}
      </>}
    </Page>
  </LabContext.Provider>
}
