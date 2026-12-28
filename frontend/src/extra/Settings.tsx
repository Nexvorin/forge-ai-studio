import { useState } from 'react'
import { Check, ChevronRight, CircleCheck, RefreshCw, RotateCcw, Save, Server } from 'lucide-react'
import { api, bytes, num, units, useAction, useQuery, useStudio, type Dict } from '../studio'
import { Button, CopyButton, Field, Loading, Notice, NumberField, Page, Panel, Readings, Reveal, TabBar, Toggle } from '../ui'
import { DeviceField } from '../modelTools'
import { MachineAdvice } from '../MachineAdvice'
import { RuntimePanel } from '../reforge/RuntimePanel'

const sections: ['interface'|'resources'|'models'|'environment', string][] =
  [['interface','Интерфейс'],['resources','Ресурсы'], ['models','Локальный сервер'], ['environment','Диагностика']]
const profiles:Record<string,string> = { balanced:'Сбалансированный', max:'Максимальная производительность',
  quiet:'Тихий', eco:'Энергоэффективный', custom:'Пользовательский' }

function Environment(){
  const {state}=useStudio()
  const {data:d,error,loading,reload}=useQuery<Dict>('environment',{})
  if(error)return <Notice tone="error">{error}</Notice>
  if(!d||loading)return <Loading/>
  const mismatch:Dict[]=d.versions.filter((v:Dict)=>!v.ok)
  const report=JSON.stringify({version:state.version,...d},null,2)
  return <>
    <div className="grid2">
      <Panel title="Окружение приложения" actions={<Button icon={RefreshCw} onClick={reload}>Проверить</Button>}>
        <div className="stack">
          <Readings className="ruled" rows={[
            ['Студия',state.version],['Система',d.system],['Python',d.version],
            ['Виртуальное окружение',d.isolated?'Подключено':'Требует проверки'],
            ['SQLite · схема '+d.schema,d.database?'Быстрая проверка пройдена':'Ошибка целостности'],
            ['Драйвер NVIDIA',state.hardware.gpus[0]?.driver],
            ['Пакеты нужных версий',num(d.versions.length-mismatch.length)+' / '+num(d.versions.length)]]}/>
          {mismatch.length || !d.database || !d.isolated ? <Notice tone="warn">Сохраните результаты работы. Проверьте окружение через мастер установки студии.</Notice>:
            <Notice tone="ok">Версии пакетов и структура базы проверены. Для проверки скорости нужен отдельный замер на модели.</Notice>}
          <div className="row"><CopyButton text={report}/><span>Скопировать диагностику</span></div>
        </div>
      </Panel>
      <Panel title="Расположение файлов">
        <div className="stack">
          {[['Библиотека',state.root],['Кэш',d.cache],['Интерпретатор',d.python]].map(([name,path])=>
            <div className="stack tight" key={path}>
              <div className="split"><h3>{name}</h3><Reveal path={path}/></div><code className="small">{path}</code>
            </div>)}
        </div>
      </Panel>
    </div>
    <Panel title="Версии зависимостей">
      <div className="table-wrap" role="region" aria-label="Версии зависимостей" tabIndex={0}><table><thead><tr><th>Пакет</th><th>Установлен</th><th>Нужная версия</th><th>Проверка</th></tr></thead>
        <tbody>{[...mismatch,...d.versions.filter((v:Dict)=>v.ok)].map(v=><tr key={v.name}><td>{v.name}</td>
          <td>{v.installed||'Не найден'}</td><td>{v.required}</td><td>{v.ok?<span className="positive">Совпадает</span>:'Проверьте'}</td></tr>)}</tbody>
      </table></div>
    </Panel>
  </>
}

type FormProps={p:Dict, change:(values:Dict)=>void}
function LocalModel({p,change}:FormProps){
  const {go}=useStudio()
  const [models,list]=useState<string[]>()
  const {run,busy,error}=useAction()
  const address=(endpoint:string)=>{change({endpoint,local_model:''});list(undefined)}
  return <div className="grid2">
    <Panel title="Подключение">
      <div className="stack">
        <div className="row">{[['LM Studio',1234],['Ollama',11434],['llama.cpp',8080],['Strata',18124]].map(([name,port])=>
          <Button key={name} onClick={()=>address('http://127.0.0.1:'+port+'/v1')}>{name}</Button>)}</div>
        <Field label="Адрес сервера" hint="Только локальный HTTP и OpenAI-совместимый интерфейс. Ключи и перенаправления не поддерживаются.">
          <input value={p.endpoint} onChange={e=>address(e.target.value)}/>
        </Field>
        <div><Button icon={Server} busy={busy} onClick={()=>run(async()=>{
          const result=await api('local_models',{endpoint:p.endpoint})
          list(result.models)
          if(result.models.length===1)change({local_model:result.models[0]})
        })}>Получить список моделей</Button></div>
        {error&&<Notice tone="error">{error}</Notice>}
        {models && !models.length && <Notice tone="warn">Сервер отвечает, но список моделей пуст.</Notice>}
        <Field label="Идентификатор модели" hint="Оставьте пустым, чтобы отключить интеллектуальный поиск на этом сервере.">
          <input value={p.local_model} list="available-models" onChange={e=>change({local_model:e.target.value})}/>
        </Field>
        <datalist id="available-models">{models?.map(m=><option value={m} key={m}/>)}</datalist>
        {!!models?.length && <div className="stack tight">{models.map(m=>
          <Button icon={p.local_model===m?Check:undefined} key={m} onClick={()=>change({local_model:m})}>{m}</Button>)}</div>}
      </div>
    </Panel>
    <Panel title="Какие данные получает модель">
      <div className="stack">
        <p>Запустите свой сервер и загрузите локальную модель. Проверьте, что сервер работает без пересылки запросов наружу.</p>
        <p className="secondary">Интеллектуальный поиск передаёт серверу ваш запрос. При дистилляции выбранный учитель получает задания и подключённые фрагменты источников.</p>
        <Notice>Некоторые серверы загружают модель в видеопамять при первом запросе. Запрос списка моделей не проверяет качество ответов.</Notice>
        <div className="row">
          <Button onClick={()=>go('distill')}>Настроить учителя<ChevronRight/></Button>
        </div>
      </div>
    </Panel>
  </div>
}

function Resources({p,change}:FormProps){
  const {state,go}=useStudio()
  const hw=state.hardware
  const card=hw.gpus.find(v=>p.device==='cuda:'+v.index)||hw.gpus[0]
  const logical=Math.min(128,hw.cpu.threads||1)
  const cores=Math.min(128,hw.cpu.cores||logical)
  function profile(key:string){
    const cap=card?.slowdown_temp
    const temp=(target:number)=>Math.max(30, Math.min(cap||target,target))
    const values:Dict={
      max: {threads:cores,gpu_temp:cap||null,busy_threshold:80},
      balanced:{threads:Math.min(4,cores),gpu_temp:temp(80),busy_threshold:65},
      quiet:{threads:Math.min(2,cores),gpu_temp:temp(68),busy_threshold:40},
      eco:{threads:Math.min(2,cores),gpu_temp:temp(73),busy_threshold:50,energy_kwh:Math.min(p.energy_kwh??.3,.3)},
    }
    change({profile:key,...values[key]})
  }
  const custom=(key:string,v:unknown)=>change({[key]:v,profile:'custom'})
  const optional=(key:string,label:string,placeholder:string,minimum:number,maximum:number)=>
    <Field label={label}><input type="number" min={minimum} max={maximum} step="any" placeholder={placeholder} value={p[key]??''}
      onChange={e=>custom(key,e.target.value===''?null:e.currentTarget.valueAsNumber)}/></Field>
  return <>
    <MachineAdvice apply={(device,threads)=>change({device,threads,profile:'custom'})}/>
    <div className="grid2">
      <Panel title="Новые эксперименты">
        <div className="stack">
          <Field label="Профиль ресурсов" hint="Меняет число потоков и пороги. Энергоэффективный профиль также ограничивает расход GPU до 0,3 кВт·ч за задачу.">
            <select value={p.profile} onChange={e=>profile(e.target.value)}>
              {Object.entries(profiles).map(([key,name])=><option key={key} value={key}>{name}</option>)}
            </select>
          </Field>
          <div className="grid2">
            <DeviceField value={p.device} onChange={device=>change({device})}/>
            <NumberField label="Потоки CPU" min={1} max={logical} value={p.threads} onChange={n=>custom('threads',n)}/>
          </div>
          <Toggle checked={p.expert} onChange={expert=>change({expert})}>Открывать расширенные настройки конструктора</Toggle>
          <Toggle checked={p.busy_guard} onChange={busy_guard=>change({busy_guard})}>Ждать снижения нагрузки на GPU, например во время игры</Toggle>
          {p.busy_guard&&<NumberField label="Задержать запуск при загрузке GPU от, %" min={1} max={100} value={p.busy_threshold}
            onChange={n=>custom('busy_threshold',n)}/>}
          <p className="secondary small">Независимо от профиля студия проверяет наличие вычислительных процессов и доступность датчиков. Частоты, вентиляторы и системный лимит мощности остаются без изменений.</p>
        </div>
      </Panel>
      <Panel title="Защитные пороги">
        <div className="stack">
          <div className="grid2">
            {optional('gpu_temp','Температура GPU, °C',card?.slowdown_temp?'По драйверу · '+card.slowdown_temp:'По датчику',30,110)}
            <NumberField label="Гистерезис, °C" min={0} max={30} value={p.hysteresis} onChange={n=>custom('hysteresis',n)}/>
            {optional('ram_gb','Предел RAM задачи, ГиБ','Без доп. ограничения',.1,100000)}
            {optional('vram_gb','Предел VRAM, ГиБ','Без доп. ограничения',.1,10000)}
            <NumberField label="Резерв на диске, ГиБ" min={.1} max={100000} step="any" value={p.disk_gb} onChange={n=>custom('disk_gb',n)}/>
            {optional('energy_kwh','Энергия GPU, кВт·ч','Без доп. ограничения',.000001,100000)}
          </div>
          <p className="secondary small">Если температура удерживается на пороге 5 секунд, обучение приостановится. Для продолжения дождитесь снижения температуры на величину гистерезиса и нажмите «Продолжить».</p>
          <Readings rows={[[card?.name||'Видеокарта',units(card?.temp,'°C')],['Порог замедления',units(card?.slowdown_temp,'°C')],
            ['Доступно RAM',bytes(hw.ram.free)],['Доступно VRAM',bytes(card?.free)]]}/>
          <div><Button variant="ghost" onClick={()=>go('hardware')}>Мониторинг оборудования<ChevronRight/></Button></div>
        </div>
      </Panel>
    </div>
    <Panel title="Стоимость электричества">
      <div className="grid2">
        <Field label="Тариф, ₽ за кВт·ч" hint="Оставьте пустым, чтобы не считать стоимость.">
          <input type="number" step="any" min={0} max={100000} placeholder="Не задан" value={p.tariff??''}
            onChange={e=>change({tariff:e.target.value===''?null:e.currentTarget.valueAsNumber})}/>
        </Field>
        <p className="secondary">При запуске задачи студия сохраняет её тариф. Расчёт основан на измеренной мощности всей видеокарты. Расход компьютера и стоимость работы CPU не учитываются.</p>
      </div>
    </Panel>
  </>
}

function Appearance(){
  const {state:{interface:p},configure,language,setLanguage,learn,go}=useStudio()
  const {run,busy}=useAction()
  return <div className="grid2">
    <Panel title="Оформление">
      <div className="stack">
        <div className="theme-choices">
          {(['dark','light'] as const).map(item=><button type="button" className={'theme-option '+item} key={item}
            aria-pressed={p.theme===item} onClick={()=>configure({theme:item})}>
            <span className="theme-swatch"><i/><i/><i/></span>
            <span>{item==='dark'?'Тёмная':'Светлая'}{p.theme===item && <Check/>}</span>
          </button>)}
        </div>
        <Field label="Язык интерфейса">
          <select value={language} onChange={e=>setLanguage(e.currentTarget.value==='en'?'en':'ru')}>
            <option value="ru">Русский</option><option value="en">English</option>
          </select>
        </Field>
        <Toggle checked={p.compact} onChange={compact=>configure({compact})}>Свернуть панель навигации</Toggle>
        <small>Настройки интерфейса применяются сразу. Введённые данные при смене языка сохраняются.</small>
      </div>
    </Panel>
    <Panel title="Запуск и подсказки">
      <div className="stack">
        <Toggle checked={p.splash} onChange={splash=>configure({splash})}>Показывать заставку при запуске</Toggle>
        <Toggle checked={p.reduced} onChange={reduced=>configure({reduced})}>Уменьшить движение</Toggle>
        <small>Студия также учитывает системный режим уменьшенной анимации.</small>
        {window.forge?.replay && <div><Button busy={busy} onClick={()=>run(async()=>window.forge?.replay?.())}>Посмотреть заставку</Button></div>}
        <hr/>
        <h3>Знакомство со студией</h3>
        <p className="secondary">Пройдено уроков · {p.completed.length} из 10</p>
        <div className="row"><Button onClick={()=>learn(0)}>Показать интерфейс</Button>
          <Button onClick={()=>go('lessons')}>Перейти к урокам</Button></div>
      </div>
    </Panel>
  </div>
}

export default function Settings(){
  const {state,refresh,toast,target}=useStudio()
  const [p,set]=useState<Dict>(state.settings)
  const [tab,select]=useState<typeof sections[number][0]>(target==='models'?'models':target==='environment'?'environment':target==='resources'?'resources':'interface')
  const {run,busy,error}=useAction()
  const dirty=JSON.stringify(state.settings)!==JSON.stringify(p)
  const change=(values:Dict)=>set(before=>({...before,...values}))
  const save=()=>run(async()=>{
    const saved=await api('settings',p)
    set(saved)
    await refresh()
    toast('Настройки сохранены')
  })
  return <Page title="Настройки" actions={tab!=='interface' && <>
    {dirty?<Button icon={RotateCcw} onClick={()=>set(state.settings)} disabled={busy}>Отменить правки</Button>:
    <span className="row muted"><CircleCheck size={16}/>Сохранено</span>}
    <Button variant="primary" icon={Save} disabled={!dirty} busy={busy} onClick={save}>Сохранить</Button>
  </>}>
    <TabBar tabs={sections} label="Параметры студии" value={tab} onChange={select}/>
    {error&&<Notice tone="error">{error}</Notice>}
    {tab==='interface'?<Appearance/>:tab==='resources'?<Resources p={p} change={change}/>:tab==='models'?<>
      <LocalModel p={p} change={change}/><RuntimePanel/>
    </>:<Environment/>}
    {dirty&&<div className="split"><p className="secondary">Настройки вступят в силу после сохранения. Параметры уже запущенных опытов сохранятся.</p>
      <Button icon={Save} busy={busy} onClick={save}>Сохранить изменения</Button></div>}
  </Page>
}
