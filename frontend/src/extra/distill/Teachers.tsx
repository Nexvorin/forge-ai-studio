import { useState } from 'react'
import { Check, CirclePlay, Pencil, Plus, RefreshCw, Trash2 } from 'lucide-react'
import { active, api, dateTime, num, shortNum, trained, units, useStudio, type Dict } from '../../studio'
import { Button, Field, ItemField, JobProgress, Modal, Notice, NumberField, Panel, PathInput, Readings, Toggle } from '../../ui'
import { CheckpointField, DeviceField, NumericOptions } from '../../modelTools'
import { RuntimeLink } from '../../reforge/RuntimePanel'
import { available, useLab } from './lab'

const specialties = ['Универсальный','Русский язык','Английский язык','Общение','Математика','Физика',
  'Программирование','Логика','Научные знания','Образование','Анализ документов','Творческое письмо']

function teacherForm(backend:string, path=''):Dict {
  return { backend, path, model:'', device:'cpu', name:'',
    endpoint:'http://127.0.0.1:1234/v1', priority:1, specialization:specialties[0], checkpoint:'last',
    options:{ context:backend==='forge'?0:4096, max_tokens:backend==='forge'?32:256, temperature:.65, top_p:.95, top_k:40, threads:2, seed:42 } }
}

export default function Teachers(){
  const {state,refresh,toast}=useStudio()
  const {study,draft,update,teacherList,activeTeacher,installation,reload,task,busy,launch,chooseTeacher,show}=useLab()
  const [form,setForm]=useState<Dict>()
  const [selected,select]=useState('')
  const [deleting,remove]=useState<Dict>()
  const [models,setModels]=useState<string[]>([])
  const t=teacherList.find(i=>i.id===selected) || teacherList.find(i=>i.id===activeTeacher?.id) || teacherList[0]
  const model=state.items.find(i=>i.id===form?.model)
  const probeJob=state.jobs.find(j=> j.kind==='distill_probe' && j.params.teacher===t?.id)
  const probe=t?.probe
  const begin=(backend:string,path='')=>{setForm(teacherForm(backend,path));setModels([])}
  const save=()=>task(async()=>{
    if (!form) return
    const gguf=form.backend==='gguf'
    let key=form.model
    if(gguf) {
      const match=state.items.find(i=>i.kind==='model' && i.meta.source_path===form.path)
      key=match?.id || (await api('link_gguf',{path:form.path,name:form.name})).id
      await refresh()
    }
    const saved=await api('teacher_save',{...form,model:key,backend:gguf?'forge':form.backend})
    select(saved.id)
    if(!study)chooseTeacher(saved.id)
    setForm(undefined)
    reload()
    toast('Профиль сохранён','ok')
  })
  return <div className="ds-library">
    <div className="stack">
      <Panel title="Мои учителя" actions={<Button icon={Plus} variant="ghost" title="Создать профиль" onClick={()=>begin('forge')}/>}>
        <div className="ds-list">
          {teacherList.map(i=><button key={i.id} type="button" aria-pressed={i.id===t?.id && !form} onClick={()=>{select(i.id);setForm(undefined)}}>
            <span>{i.name}</span><small>{i.info.backend} · {i.probe?units(i.probe.request?.tps,'ток/с',1):'Без проверки'}</small>
          </button>)}
          {!teacherList.length && <p className="muted">У одной модели может быть несколько профилей с разными инструкциями и параметрами.</p>}
        </div>
      </Panel>
      <Panel title="На компьютере">
        <div className="stack">
          <RuntimeLink info={installation}/>
          <Button onClick={()=>begin('api')}>Подключить сервер</Button>
          <Button onClick={()=>begin('gguf')}>Выбрать GGUF</Button>
        </div>
      </Panel>
    </div>
    {form ? <Panel title={form.id?'Изменить профиль':'Новый учитель'}>
      <div className="stack">
        <div className="grid2">
          <Field label="Подключение"><select value={form.backend} onChange={e=>begin(e.target.value)} disabled={!!form.id}>
            <option value="forge">Из библиотеки</option><option value="gguf">Файл GGUF на CPU</option>
            <option value="api">Сервер на этом ПК</option>
          </select></Field>
          <Field label="Название профиля"><input maxLength={180} value={form.name} onChange={e=>setForm({...form,name:e.target.value})}/></Field>
        </div>
        {form.backend==='forge' && <>
          <ItemField label="Модель из библиотеки" kind="model" value={form.model} filter={trained}
            onChange={model=>{const item=state.items.find(i=>i.id===model);setForm({...form,model,checkpoint:'last',device:'cpu',
              name:form.name||item?.name||'',options:{...form.options,context:0,max_tokens:Math.min(256,Math.floor(item?.meta.config.context/2)||32)}})}}/>
          <div className="grid2"><CheckpointField model={model} value={form.checkpoint} onChange={checkpoint=>setForm({...form,checkpoint})}/>
            <DeviceField value={form.device} cpuOnly={!!model?.meta.inference_only} onChange={device=>setForm({...form,device})}/></div>
        </>}
        {form.backend==='gguf' && <PathInput label="Путь к GGUF" value={form.path} onChange={path=>setForm({...form,path})}/>}
        {form.backend==='api' && <>
          <Field label="Локальный адрес" hint="Подходит OpenAI-совместимый режим LM Studio, Ollama, llama.cpp или Harness.">
            <input value={form.endpoint} onChange={e=>{setModels([]);setForm({...form,endpoint:e.target.value})}}/>
          </Field>
          <div className="row">{[['LM Studio',1234],['Ollama',11434],['llama.cpp',8080],['Strata',18124],['Basalt',18125]].map(([name,port])=>
            <Button key={name} onClick={()=>{setModels([]);setForm({...form,model:'',endpoint:'http://127.0.0.1:'+port+'/v1'})}}>{name}</Button>)}</div>
          <div className="ds-inline">
            <Field label="Идентификатор модели"><input list="local-names" value={form.model} onChange={e=>setForm({...form,model:e.target.value})}/></Field>
            <datalist id="local-names">{models.map(name=><option key={name}>{name}</option>)}</datalist>
            <Button icon={RefreshCw} busy={busy} onClick={()=>task(async()=>{
              const r=await api('local_models',{endpoint:form.endpoint})
              setModels(r.models)
              setForm({...form,model:r.models[0]||'',name:form.name||r.models[0]||''})
              toast('Доступно моделей · '+r.models.length)
            })}>Найти модели</Button>
          </div>
        </>}
        <div className="grid2">
          <Field label="Специализация"><input list="specialties" value={form.specialization} onChange={e=>setForm({...form,specialization:e.target.value})}/></Field>
          <datalist id="specialties">{specialties.map(s=><option key={s}>{s}</option>)}</datalist>
          <NumberField label="Приоритет учителя" value={form.priority} min={1} max={100} onChange={priority=>setForm({...form,priority})}/>
        </div>
        <Field label="Системная инструкция"><textarea rows={3} value={form.options.system || ''}
          onChange={e=>setForm({...form,options:{...form.options,system:e.target.value}})}/></Field>
        <NumericOptions cols={3} values={form.options} onChange={(k,n)=>setForm({...form,options:{...form.options,[k]:n}})}
          fields={[[ 'context','Контекст',0,131072,'0 выбирает до 4 096 токенов'],['max_tokens','Предел ответа',1,32768],
            ['temperature','Температура',0,2,undefined,.05],['top_p','Top-p',.0001,1,undefined,.01],
            ['top_k','Top-k',0,32768,'Только Forge и llama.cpp'],['seed','Seed',0,2147483647],
            ['threads','Потоки CPU',1,128]]}/>
        <details className="fold"><summary>Лимиты и лицензия</summary>
          <div className="stack">
            <div className="grid2">{[['ram_gb','Память, ГиБ'],['vram_gb','Видеопамять, ГиБ']].map(([k,label])=>
              <Field key={k} label={label} hint="Пустое поле использует общие ограничения"><input type="number" min=".1" step=".1"
                value={form[k]??''} onChange={e=>setForm({...form,[k]:e.target.value?Number(e.target.value):null})}/></Field>)}</div>
            <Field label="Условия использования"><textarea value={form.license || ''} onChange={e=>setForm({...form,license:e.target.value})}/></Field>
          </div>
        </details>
        <div className="row">
          <Button variant="primary" disabled={!form.name.trim() || !(form.model || form.path)} busy={busy}
            onClick={save}>Сохранить профиль</Button>
          <Button onClick={()=>setForm(undefined)}>Отмена</Button>
        </div>
      </div>
    </Panel> : t ? <Panel title={t.name} actions={<>
      <Button variant="ghost" icon={Pencil} title="Редактировать учителя" onClick={()=>t.backend==='strata'?setForm({...teacherForm('api'),endpoint:'http://127.0.0.1:18124/v1',name:t.name}):setForm(t)}/>
      <Button variant="ghost" icon={Trash2} title="Удалить подключение" onClick={()=>remove(t)}/>
    </>}>
      <div className="stack">
        {t.backend==='strata' && <Notice tone="warn">Для прежнего профиля Strata используйте локальный API. Кнопка редактирования откроет новый профиль, исходный сохранится.</Notice>}
        <div className="grid2"><Readings rows={[
          ['Семейство',t.info.family],['Архитектура',t.info.architecture],['Параметры',shortNum(t.info.parameters)],
          ['Формат',t.info.format],['Квантование',t.info.quantization],['Контекст',num(t.options.context)+' / '+num(t.info.max_context)]
        ]}/><Readings rows={[
          ['Движок',t.info.backend],['Специализация',t.specialization],
          ['Последняя проверка',probe?dateTime(probe.at):'Не проводилась'],
          ['Первый фрагмент',units(probe?.request?.ttft_ms,'мс',1)],
          ['Обработка ввода',units(probe?.request?.prefill_tps,'ток/с',1)],
          ['Генерация',units(probe?.request?.decode_tps,'ток/с',1)],
          ['Пик VRAM',probe?.request?.peak_vram_bytes == null?'Нет данных':units(probe.request.peak_vram_bytes/2**20,'МиБ',1)]
        ]}/></div>
        <p className="secondary">Лицензия · {t.license || 'Нет сведений. Проверьте условия источника перед обучением.'}</p>
        {probe && <>
          <h3>Ответ на проверочный запрос</h3><pre className="ds-raw">{probe.request.text}</pre>
          <Readings rows={[[ 'Шаблон и ответ по образцу',available(probe.capabilities.template)],
            ['Служебные токены',available(probe.capabilities.special_tokens)],['Логиты',available(probe.capabilities.logits)],
            ['Logprobs',available(probe.capabilities.logprobs)],['Пакетная обработка',available(probe.capabilities.batch)],
            ['JSON',available(probe.capabilities.json)]]}/>
        </>}
        {probeJob && <JobProgress id={probeJob.id}/>}
        <div className="row">
          <Button icon={CirclePlay} disabled={t.backend==='strata' || (probeJob && active(probeJob))} busy={busy}
            onClick={()=>launch('distill_probe','Проверка · '+t.name.slice(0,150),{teacher:t.id})}>Проверить подключение</Button>
          {!study && t.backend!=='strata' && <Button icon={Check} variant="primary" onClick={()=>{chooseTeacher(t.id);show('overview')}}>Выбрать учителем</Button>}
        </div>
        {!study && teacherList.length>1 && <details className="fold"><summary>Другие учителя для этой программы</summary>
          <div className="stack">{teacherList.filter(v=>v.id!==activeTeacher?.id).map(v=>
            <Toggle key={v.id} disabled={!activeTeacher} checked={draft.teachers.includes(v.id)}
              onChange={on=>update({teachers:on?[...draft.teachers,v.id]:draft.teachers.filter((id:string)=>id!==v.id)})}>{v.name}</Toggle>)}</div>
        </details>}
        {study && <Notice>Эксперимент хранит настройки учителя на момент создания. Чтобы применить изменения, откройте новую версию.</Notice>}
      </div>
    </Panel>:<Panel title="Подключить первого учителя">
      <div className="stack">
        <p className="secondary">Для передачи навыка по тексту можно использовать модель с другим словарём. Выберите локальные веса или запущенный сервер.</p>
        <div className="row"><Button variant="primary" icon={Plus} onClick={()=>begin('forge')}>Из библиотеки</Button>
          <Button onClick={()=>begin('gguf')}>Из GGUF</Button><Button onClick={()=>begin('api')}>С локального сервера</Button></div>
      </div>
    </Panel>}
    {deleting && <Modal title="Удалить подключение?" onClose={()=>remove(undefined)} actions={<>
      <Button onClick={()=>remove(undefined)}>Отмена</Button>
      <Button variant="danger" busy={busy} onClick={()=>task(async()=>{
        await api('teacher_delete',{id:deleting.id})
        update({teachers:draft.teachers.filter((id:string)=>id!==deleting.id)})
        remove(undefined);select('');reload()
      })}>Удалить подключение</Button></>}>
      <p>Профиль «{deleting.name}» исчезнет из списка. Файлы модели и сохранённые эксперименты останутся на месте.</p>
    </Modal>}
  </div>
}
