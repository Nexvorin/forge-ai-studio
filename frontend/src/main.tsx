import { Component, lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, type ComponentType, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowLeft, ArrowRight, Blend, BookOpen, Box, Braces, Play, Waypoints, ChevronDown, CircleAlert, CircleCheck, CircleHelp,
  Cpu, Database, FileSearch, FlaskConical, FolderInput, GitBranch, HardDrive, History, House, Info,
  ListChecks, Menu, MessageSquare, Network, RotateCw, Search, Folder, GraduationCap, ScanLine, ImagePlus, PanelLeft,
  Settings, SlidersHorizontal, X, type LucideIcon,
} from 'lucide-react'
import { active, api, dateTime, errorText, itemRoute, kindText, StudioContext, useStudio,
  type Job, type PageId, type Studio, type StudioState, type ToastKind, type Preferences } from './studio'
import { Button, Empty, Loading, Modal, Notice } from './ui'
import Guide from './Guide'
import './design.css'
import './shell.css'
import './violet.css'
import './reforge/theme.css'
import { ModeSwitch } from './reforge/ModeSwitch'
import { LessonCoach } from './reforge/LessonCoach'
import { jobPage, jobTarget } from './reforge/projects'

const pages: Record<PageId, [string, LucideIcon]> = {
  home: ['Главная', House], models: ['Модели', Box], create: ['Создание модели', Network],
  chat: ['Чат', MessageSquare], knowledge: ['База знаний', BookOpen], datasets: ['Датасеты', Database],
  search: ['Поиск данных', FileSearch], prepare: ['Обработка данных', FolderInput], tokenizers: ['Токенизаторы', Braces],
  train: ['Обучение', Play], tune: ['Дообучение', SlidersHorizontal], experiments: ['Эксперименты', FlaskConical],
  evolution: ['Эволюция модели', GitBranch], test: ['Тестирование', Blend], queue: ['Очередь задач', ListChecks],
  hardware: ['Оборудование', Cpu], storage: ['Хранилище', HardDrive], settings: ['Настройки', Settings],
  distill: ['Дистилляция', Waypoints], projects: ['Проекты', Folder], lessons: ['Уроки', GraduationCap],
  language: ['Языковые модели', MessageSquare], vision: ['Распознавание', ScanLine], imaging: ['Генерация изображений', ImagePlus],
}
const textPages: PageId[] = ['language','search','prepare','tokenizers','create','train','tune','chat','knowledge','distill','test','experiments','evolution']
const catalog = import.meta.glob<{ default: ComponentType }>(['./pages/*.tsx','./extra/*.tsx','./vision/Vision.tsx','./imaging/Imaging.tsx'])
const views = Object.fromEntries(Object.entries(catalog).map(([name, loader]) => [
  name.split('/').at(-1)!.slice(0, -4).toLowerCase(), lazy(loader),
]))

type Destination = { page: PageId, target: string }
type Toast = { id: number, message: string, kind: ToastKind }

function readLocation(): Destination {
  const { page, target } = history.state || {}
  return { page: Object.hasOwn(pages, page) ? page : 'home', target: typeof target === 'string' ? target : '' }
}

class Boundary extends Component<{ children: ReactNode }, { error?: string }> {
  state: { error?: string } = {}
  static getDerivedStateFromError(error: unknown) { return { error: errorText(error) } }
  render() {
    if (this.state.error) return <Empty title="Не удалось отобразить раздел" icon={CircleAlert}
      actions={<Button icon={RotateCw} onClick={() => this.setState({ error: '' })}>Повторить</Button>}>{this.state.error}</Empty>
    return this.props.children
  }
}

function Palette({ close }: { close: () => void }) {
  const { state, go } = useStudio()
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState(0)
  const list = useRef<HTMLDivElement>(null)
  const commands: (Destination & { name: string, type: string })[] = [
    { page: 'language', target: 'demo', name: 'Первое обучение на CPU', type: 'Действие' },
    { page: 'create', target: '', name: 'Создать модель', type: 'Действие' },
    { page: 'prepare', target: '', name: 'Добавить данные', type: 'Действие' },
    { page: 'chat', target: 'new', name: 'Новый чат', type: 'Действие' },
    { page: 'queue', target: 'chains', name: 'Цепочки задач', type: 'Действие' },
    ...(Object.keys(pages) as PageId[]).map(page => ({ page, target: '', name: pages[page][0], type: 'Раздел' })),
    ...state.items.map(item => ({ page: itemRoute[item.kind], target: item.id, name: item.name, type: pages[itemRoute[item.kind]][0] })),
    ...state.jobs.map(job => ({ page: jobPage(job), target: jobTarget(job), name: job.name, type: kindText[job.kind] || 'Задача' })),
    ...state.chats.map(chat => ({ page: 'chat' as const, target: chat.id, name: chat.name, type: 'Диалог' })),
  ]
  const terms = query.toLocaleLowerCase().trim().split(/\s+/)
  const matches = commands.filter(c => terms.every(t => (c.name + ' ' + c.type).toLocaleLowerCase().includes(t))).slice(0, 60)
  const index = Math.max(0, Math.min(selected, matches.length - 1))
  useEffect(() => { list.current?.children[index]?.scrollIntoView({ block: 'nearest' }) }, [index, query])
  const choose = (item: Destination) => { close(); go(item.page, item.target) }
  return <Modal title="Быстрый переход" onClose={close} className="palette">
    <div className="palette-input">
      <Search/><input data-focus type="search" aria-label="Искать команды, модели, данные и чаты" placeholder="Команды, модели, данные и чаты"
        role="combobox" aria-expanded aria-controls="matches" aria-activedescendant={matches.length ? 'cmd-' + index : undefined}
        value={query} onChange={e => { setQuery(e.target.value); setSelected(0) }}
        onKeyDown={e => {
          if (e.key === 'Escape') { e.preventDefault(); close(); return }
          if (!matches.length) return
          if (e.key === 'Enter') { e.preventDefault(); choose(matches[index]) }
          if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
            e.preventDefault()
            setSelected((index + (e.key === 'ArrowDown' ? 1 : -1) + matches.length) % matches.length)
          }
        }}/>
    </div>
    <div className="palette-list" id="matches" ref={list} role="listbox" aria-label="Результаты поиска">
      {matches.map((item, i) => {
        const Icon = pages[item.page][1]
        return <button key={item.page + item.target + i} id={'cmd-' + i} type="button" role="option" tabIndex={-1}
          aria-selected={i === index} onMouseDown={event => event.preventDefault()} onClick={() => choose(item)}>
          <Icon/><span className="truncate">{item.name}</span><small>{item.type}</small>
        </button>
      })}
    </div>
    {!matches.length && <Empty title="Совпадений нет">Попробуйте часть названия</Empty>}
    <footer className="palette-foot"><kbd>↑</kbd><kbd>↓</kbd> Перейти <kbd>Enter</kbd> Открыть <kbd>Esc</kbd> Закрыть</footer>
  </Modal>
}

function Sidebar({ close }: { close?: () => void }) {
  const { page, state, go }=useStudio()
  const mainPage:PageId = ['settings','hardware','storage'].includes(page)?'settings':
    ['vision','imaging',...textPages].includes(page)?'projects':page
  function link(id:PageId,label=pages[id][0]) {
    const Icon=pages[id][1]
    return <div key={id} className={'nav-entry'+(mainPage===id?' current':'')}>
      <button type="button" title={label} aria-label={label} aria-current={page===id?'page':undefined}
        data-learn={'nav-'+id} onClick={()=>{go(id);close?.()}}>
        <Icon/><span>{label}</span>
        {id==='queue' && state.jobs.some(active) && <i className="live-dot" aria-label="В работе"/>}
      </button>
    </div>
  }
  return <aside className="sidebar" aria-label="Лаборатория">
    <div className="brand">
      <button type="button" onClick={()=>{go('home');close?.()}} aria-label="Forge AI Studio">
        <img src="/forge.svg" width="44" height="50" alt=""/><span>Forge AI Studio</span>
      </button>
      {close && <Button title="Закрыть меню" icon={X} variant="ghost" onClick={close}/>}
    </div>
    <nav aria-label="Разделы"><div className="nav-group">
      {link('home')}{link('projects')}{link('datasets')}{link('models')}{link('queue','Очередь обучения')}{link('lessons')}
    </div></nav>
    <div className="sidebar-bottom">
      {link('settings')}
      <div className="local-caption" title={'Локальная версия '+state.version}><span>v{state.version}</span></div>
    </div>
  </aside>
}

function TextTools(){
  const {page,go,expert}=useStudio()
  const [more,setMore]=useState(false)
  const primary:PageId[]=['language','prepare','create','train','chat']
  const expanded=expert||more
  const shown=expanded?textPages:primary.includes(page)?primary:[...primary,page]
  return <nav className="text-tools" aria-label="Инструменты языковых моделей">
    {shown.map(id=>{
      const Icon=pages[id][1]
      return <button key={id} type="button" aria-current={page===id?'page':undefined} onClick={()=>go(id)}
        data-learn={'tool-'+id}><Icon/>{pages[id][0]}</button>
    })}
    {!expert&&<button type="button" className="text-more" aria-expanded={more} onClick={()=>setMore(!more)}>
      {more?'Свернуть':'Все инструменты'}<ChevronDown/>
    </button>}
  </nav>
}

function Shell({ error }: { error: string }) {
  const { page, target, state, go, refresh, setLanguage, language, configure } = useStudio()
  const compact = state.interface.compact
  const [overlay, setOverlay] = useState<'menu' | 'palette' | 'history' | 'guide' | null>(null)
  const main = useRef<HTMLElement>(null)
  const hide = useCallback(() => setOverlay(null), [])
  const toggle = useCallback(() => {
    if (window.innerWidth <= 760) setOverlay('menu')
    else void configure({compact:!compact})
  }, [compact,configure])
  useEffect(() => {
    document.title = pages[page][0] + ' · Forge AI Studio'
  }, [page, language])
  useEffect(() => {
    hide()
    main.current?.scrollTo(0, 0)
    main.current?.focus({ preventScroll: true })
  }, [page, target, hide])
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (e.code==='F1' && !document.querySelector('dialog[open]')) {
        e.preventDefault()
        setOverlay('guide')
        return
      }
      if (!e.ctrlKey || e.altKey || e.repeat || document.querySelector('dialog[open]')) return
      if (!['KeyK', 'KeyB', 'KeyN', 'KeyJ', 'Comma'].includes(e.code)) return
      e.preventDefault()
      if (e.code === 'KeyK') setOverlay('palette')
      else if (e.code === 'KeyB') toggle()
      else if (e.code === 'KeyN') go('chat', 'new')
      else if (e.code === 'KeyJ') go('queue')
      else go('settings')
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  }, [go, toggle])
  const home=page==='home'
  const text=textPages.includes(page)
  const position = history.state?.position || 0
  const last = Number(sessionStorage.getItem('forge-last-page') || 0)
  const Current = views[page]
  return <div className={'shell' + (compact ? ' compact-nav' : '') + (home ? ' home-shell':'') + (window.forge?' desktop-shell':'')}>
    <Sidebar/>
    <div className="workspace">
      <header className="appbar">
        <div className="appbar-start">
          <Button variant="ghost" className="expand-toggle" icon={PanelLeft}
            title={(compact?'Развернуть панель':'Свернуть панель')+' (Ctrl+B)'} onClick={toggle}/>
          <Button variant="ghost" className="mobile-menu" icon={Menu} title="Открыть меню" onClick={()=>setOverlay('menu')}/>
          <div className="journey" hidden={!position && !last}>
            <Button variant="ghost" icon={ArrowLeft} disabled={!position} title="Назад" onClick={()=>history.back()}/>
            <Button variant="ghost" icon={ArrowRight} disabled={last<=position} title="Вперёд" onClick={()=>history.forward()}/>
          </div>
          {!home && <button className="quick-find" title="Поиск и команды (Ctrl+K)" aria-keyshortcuts="Control+k" onClick={()=>setOverlay('palette')}>
            <Search/><span>Поиск и команды</span><kbd aria-hidden="true">Ctrl K</kbd>
          </button>}
        </div>
        <div className="appbar-actions">
          {home && <Button variant="ghost" icon={Search} title="Поиск и команды (Ctrl+K)" onClick={()=>setOverlay('palette')}/>}
          {!home && (page==='vision'||page==='imaging'||text&&page!=='create'&&page!=='tune') && <ModeSwitch/>}
          {!home && <Button variant="ghost" className="app-history" icon={History} title="История действий" onClick={()=>setOverlay('history')}/>}
          <Button variant="ghost" icon={CircleHelp} title="Помощь по разделу (F1)" aria-keyshortcuts="F1" onClick={()=>setOverlay('guide')}/>
          <Button variant="ghost" className="locale" aria-label={language==='en'?'EN → RU':'RU → EN'} title={language==='en'?'Русский (RU)':'English (EN)'}
            onClick={()=>setLanguage(language==='en'?'ru':'en')}>{language==='en'?'EN':'RU'}<ChevronDown/></Button>
        </div>
      </header>
      {error && <div className="disconnect"><Notice tone="error">{error} <button className="text-link" onClick={refresh}>Повторить</button></Notice></div>}
      <main ref={main} tabIndex={-1}>
        {text && <TextTools/>}
        {['settings','hardware','storage'].includes(page) && <nav className="text-tools system-tools" aria-label="Система">
          {(['settings','hardware','storage'] as const).map(id=>{
            const Icon = pages[id][1]
            return <button type="button" key={id} aria-current={page===id?'page':undefined} onClick={()=>go(id)}><Icon/>{pages[id][0]}</button>
          })}
        </nav>}
        <Boundary key={state.root + page + '/' + target}>
          <Suspense fallback={<div className="page"><Loading text="Открываем раздел"/></div>}>
            {Current ? <Current/> : <Empty title="Модуль не найден" actions={<Button onClick={() => go('home')}>На главную</Button>}>Проверьте целостность установки.</Empty>}
          </Suspense>
        </Boundary>
      </main>
    </div>
    {overlay === 'menu' && <Modal title="Разделы" className="menu-modal" onClose={hide}><div onClick={e => { if ((e.target as HTMLElement).closest('button:not(.nav-disclose)')) hide() }}><Sidebar close={hide}/></div></Modal>}
    {overlay === 'palette' && <Palette close={hide}/>}
    {overlay === 'guide' && <Guide title={pages[page][0]} close={hide}/>}
    {overlay === 'history' && <Modal title="История действий" onClose={hide}>
      {state.activity.length ? <ol className="activity-log">{state.activity.map((event, i) => <li key={i}><small>{dateTime(event.time)}</small>{event.text}</li>)}</ol>
        : <Empty title="История пока пуста">Здесь появятся записи о действиях в лаборатории.</Empty>}
    </Modal>}
  </div>
}

function App() {
  const [destination, setDestination] = useState(readLocation)
  const [language,updateLanguage] = useState<'ru'|'en'>(document.documentElement.lang === 'en' ? 'en':'ru')
  const [lesson, startLesson] = useState<{number:number,attempt:number}|null>(null)
  const initialized = useRef(false)
  const [state, setState] = useState<StudioState>()
  const [error, setError] = useState('')
  const [notices, setNotices] = useState<Toast[]>([])
  const number = useRef(0)
  const remove = useCallback((id: number) => setNotices(list => list.filter(item => item.id !== id)), [])
  const toast = useCallback((message: string, kind: ToastKind = 'ok') => {
    const id = ++number.current
    setNotices(list => [...list.filter(item => item.message !== message).slice(-2), { id, message, kind }])
    window.setTimeout(() => remove(id), kind === 'error' ? 9000 : 4500)
  }, [remove])
  const go = useCallback((page: PageId, target = '') => {
    if(page==='home' && target.startsWith('demo')) page='language'
    if (history.state?.page !== page || (history.state?.target || '') !== target) {
      const position=(history.state?.position || 0)+1
      history.pushState({ page, target, position }, '')
      sessionStorage.setItem('forge-last-page',String(position))
    }
    setDestination({ page, target })
  }, [])
  useEffect(()=>{
    const showQueue=()=>go('queue')
    window.addEventListener('forge-queue',showQueue)
    return ()=>window.removeEventListener('forge-queue',showQueue)
  },[go])
  const last = useRef(new Map<string, Job['status']>())
  const updating = useRef(0)
  const refresh = useCallback(async () => {
    const revision = ++updating.current
    try {
      const next = await api<StudioState>('state', {}, AbortSignal.timeout(12000))
      if (revision !== updating.current) return
      for (const job of next.jobs) {
        const prior = last.current.get(job.id)
        if ((prior === 'running' || prior === 'queued') && prior !== job.status && !active(job)) {
          if (job.status === 'failed') toast(job.name + '. ' + (job.error || 'Задача завершилась с ошибкой.'), 'error')
          else if (job.status === 'completed' && job.kind !== 'generate') toast(job.name + ' · Готово')
        }
      }
      last.current = new Map(next.jobs.map(job => [job.id, job.status]))
      setState(next)
      setError('')
    } catch (e) {
      if (revision === updating.current) setError(e instanceof DOMException ? 'Сервис занят. Повторяем подключение.' : errorText(e))
    }
  }, [toast])
  useEffect(() => {
    let closed = false
    let timer: number
    const poll = async () => {
      await refresh()
      if (!closed) timer = window.setTimeout(poll, document.hidden ? 7500 : [...last.current.values()].includes('running') ? 950 : 2400)
    }
    const pop = () => setDestination(readLocation())
    const focus = () => { if (!document.hidden) refresh() }
    window.addEventListener('popstate', pop)
    document.addEventListener('visibilitychange', focus)
    poll()
    return () => {
      closed = true
      clearTimeout(timer)
      window.removeEventListener('popstate', pop)
      document.removeEventListener('visibilitychange', focus)
    }
  }, [refresh])
  const submit: Studio['submit'] = useCallback(async (kind, name, params, schedule = {}) => {
    const job = await api<Job>('submit', { kind, name: name.trim(), params, ...schedule })
    window.dispatchEvent(new CustomEvent('forge-submitted',{detail:job}))
    await refresh()
    return job
  }, [refresh])
  const configure = useCallback<Studio['configure']>(async changes=>{
    try {
      const ui=await api<Preferences>('interface',changes)
      setState(s=>s && {...s,interface:ui})
      if('theme' in changes || 'splash' in changes || 'reduced' in changes)
        await window.forge?.appearance?.({theme:ui.theme,splash:ui.splash,reduced:ui.reduced})
    } catch (e) { toast(errorText(e),'error') }
  },[toast])
  const setExpert = useCallback(async (expert:boolean)=>{
    try{
      const settings = await api('settings',{expert})
      setState(s=>s && {...s,settings})
    }catch(e){ toast(errorText(e),'error') }
  },[toast])
  const setLanguage = useCallback(async (next:'ru'|'en')=>{
    try{
      await window.forge?.setLanguage?.(next)
      setNotices([])
      document.documentElement.lang=next
      window.dispatchEvent(new Event('forge-language'))
      history.replaceState(history.state,'',next==='en'?'/en/':'/')
      updateLanguage(next)
      await refresh()
    } catch(e){toast(errorText(e),'error')}
  },[refresh,toast])
  const learn=useCallback((number:number)=>{
    if(number===0) void configure({intro:false})
    const attemptKey='forge-lesson-'+number
    sessionStorage.setItem(attemptKey,String(1+Number(sessionStorage.getItem(attemptKey)||0)))
    window.dispatchEvent(new CustomEvent('forge-lesson-start',{detail:number}))
    startLesson({number,attempt:Number(sessionStorage.getItem(attemptKey))})
  },[configure])
  useEffect(()=>{ if (error && !state) window.forge?.ready?.(null) },[error,state])
  const ui=state?.interface
  useEffect(()=>{
    if(!ui) return
    document.documentElement.dataset.theme=ui.theme
    document.documentElement.dataset.motion=ui.reduced?'reduce':'auto'
    if(initialized.current)return
    initialized.current=true
    const ready=async()=>{
      // When the native startup view covers the window, Chromium can suppress
      // animation frames. Layout is available as soon as the DOM is committed.
      await Promise.race([
        document.fonts.ready.then(()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))),
        new Promise(resolve=>window.setTimeout(resolve,240)),
      ])
      const rect=document.querySelector('.shell>.sidebar .brand img')?.getBoundingClientRect()
      window.forge?.ready?.(rect?.width?{x:rect.x,y:rect.y,width:rect.width,height:rect.height}:null)
    }
    void ready()
  },[ui])
  const context = useMemo(()=>state && {
    state, refresh, go, toast, submit, ...destination, language, setLanguage, configure,
    expert:Boolean(state.settings.expert),setExpert,learn,
  },[state,refresh,go,toast,submit,destination,language,setLanguage,configure,setExpert,learn])
  if (!context) return <div className="connecting">
    <img src="./forge.svg" width={44} alt=""/><h1>Forge AI Studio</h1>
    {error ? <><Notice tone="error">{error}</Notice><Button icon={RotateCw} onClick={refresh}>Повторить</Button></> : <Loading text="Подключаемся к локальному сервису"/>}
  </div>
  return <StudioContext.Provider value={context}>
    <Shell error={error}/>
    {lesson!==null && <LessonCoach key={lesson.number+'-'+lesson.attempt} number={lesson.number} close={()=>startLesson(null)}/>}
    <div className="toasts" aria-live="polite">{notices.map(item => {
      const Icon = item.kind === 'error' ? CircleAlert : item.kind === 'ok' ? CircleCheck : Info
      return <div key={item.id} className={'toast tone-' + item.kind}><Icon/><span>{item.message}</span>
        <Button variant="ghost" icon={X} className="slim" title="Скрыть уведомление" onClick={() => remove(item.id)}/>
      </div>
    })}</div>
  </StudioContext.Provider>
}

createRoot(document.getElementById('root')!).render(<Boundary><App/></Boundary>)
