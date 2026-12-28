import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { ArrowDown, ArrowUp, BookOpen, Boxes, ChevronRight, CodeXml, Download, GitBranch, History, MessageSquare, Pencil, Plus, RotateCcw, Settings2, Square } from 'lucide-react'
import { active, api, dateTime, num, trained, useAction, useQuery, useStudio, type Chat as Thread, type Dict, type Item, type Job, type Message } from '../studio'
import { Button, CopyButton, Empty, Field, ItemField, Loading, Modal, Notice, Page, Reveal } from '../ui'
import { blocked, CheckpointField } from '../modelTools'
import { AnswerStats, defaultGeneration, GenerationOptions, Rating, tokenCount, visibleText } from '../Generation'
import { DocumentModal } from '../documents'
import '../chat.css'

const RichText = lazy(() => import('../RichText'))
type Settings = { name:string, model:string, checkpoint:string, knowledge:string | null, options:Dict }
type ChatResult = { chat:Thread, messages:Message[] }
type Action = 'send' | 'continue' | 'regenerate'

function HistoryDialog({ thread, close }: { thread?:string, close:()=>void }) {
  const { state,go } = useStudio()
  const [query,setQuery] = useState('')
  const { data,loading,error } = useQuery<{chats: Thread[]}>('chat_search',query.trim() ? {query} : null,0,180)
  const chats = data?.chats || state.chats
  return <Modal title="История диалогов" onClose={close} actions={<Button icon={Plus} onClick={() => { close(); go('chat','new') }}>Новый чат</Button>}>
    <div className="stack">
      <input data-focus type="search" aria-label="Найти в диалогах" placeholder="Название или фрагмент сообщения" value={query} onChange={e => setQuery(e.target.value)}/>
      {error && <Notice tone="error">{error}</Notice>}
      {loading ? <Loading/> : !chats.length ? <Empty title="Нет диалогов по этому запросу"/> : <div className="stack tight">
        {chats.map(chat => <button type="button" key={chat.id} className="thread-link" aria-pressed={chat.id === thread}
          onClick={() => { close(); go('chat',chat.id) }}>
          <strong>{chat.name}</strong><small>{state.items.find(i => i.id === chat.model)?.name || 'Модель недоступна'} · {dateTime(chat.updated)}</small>
        </button>)}
      </div>}
    </div>
  </Modal>
}

function OptionsDialog({ settings,model,save,close }: { settings:Settings, model?:Item, save:(next:Settings)=>Promise<void>, close:()=>void }) {
  const [value,setValue] = useState(settings.options)
  const [name,setName] = useState(settings.name)
  const { busy,run,error } = useAction()
  const { state } = useStudio()
  return <Modal title="Настройки диалога" className="wide" onClose={close} actions={<>
    <Button variant="ghost" onClick={close}>Отмена</Button>
    <Button form="chat-options" type="submit" variant="primary" busy={busy} disabled={!name.trim() || !!blocked(value.device,state.hardware) || value.context === 1}>Применить</Button>
  </>}>
    <form id="chat-options" className="stack" onSubmit={e => { e.preventDefault(); run(async () => {
      await save({ ...settings, name:name.trim(), options:value })
      close()
    }) }}>
      <Field label="Название чата"><input value={name} maxLength={160} onChange={e => setName(e.target.value)}/></Field>
      <GenerationOptions value={value} set={setValue} model={model}/>
      {error && <Notice tone="error">{error}</Notice>}
    </form>
  </Modal>
}

function Sources({ entries }: { entries:Dict[] }) {
  const [selected,setSelected] = useState<Dict>()
  return <details className="sources">
    <summary>Источники · {num(entries.length)}</summary>
    <div className="stack">
      {entries.map((entry,index) => <div key={index} className="stack tight">
        <button type="button" className="text-link" title={entry.source} onClick={() => setSelected(entry)}>
          [{index+1}] {entry.title || String(entry.source || '').split(/[\\/]/).at(-1) || 'Документ ' + entry.doc_id}
          {entry.position != null && <> · запись {num(entry.position)}</>} · символы {num(entry.start + 1)}–{num(entry.end)}
        </button>
        <div className="plain-answer small">{entry.text}</div>
      </div>)}
    </div>
    {selected && <DocumentModal dataset={selected.dataset_id} id={selected.doc_id} onClose={() => setSelected(undefined)}/>}
  </details>
}

function GroundingNotice({ meta }: { meta:Dict }) {
  const info = meta.grounding
  if (meta.action === 'continue' && meta.sources?.length)
    return <small>Источники относятся к первой части ответа. При продолжении новый поиск не выполнялся.</small>
  if (!info || meta.action === 'continue') return null
  return <>
    {!info.found && <small className="warning">Совпадений в базе нет. Модель отвечала без материалов базы.</small>}
    {info.invalid > 0 && <small className="warning">Часть фрагментов не совпала с документами. Обновите индекс базы.</small>}
    {info.omitted ? <small className="warning">Модель получила неполный запрос. Источники нельзя подтвердить.</small>
      : info.found > info.invalid && !info.included && <small className="warning">Цитаты не поместились в контекст. Модель получила вопрос без материалов базы.</small>}
    {info.shortened > 0 && <small>Цитаты сокращены. По ссылкам открываются полные документы.</small>}
    {info.dropped > 0 && <small>Ранние реплики не вошли в запрос. Они сохранены в истории.</small>}
    {info.estimated ? <small>Для локального сервера объём запроса оценён по размеру текста в байтах.</small>
      : !info.omitted && info.reply_tokens < (meta.options?.max_tokens || 64) &&
        <small className="warning">Лимит ответа с учётом контекста · {tokenCount(info.reply_tokens)}</small>}
  </>
}

function MessageBody({ message,last,busy,runAgain,branch }: {
  message:Message, last:boolean, busy:boolean, runAgain:(action:Action)=>void, branch:(message:Message,edit:boolean)=>void
}) {
  const { state } = useStudio()
  const isUser = message.role === 'user'
  const [source,setSource] = useState(false)
  const model = state.items.find(item => item.id === message.meta.model)
  const raw = <div className="plain-answer">{visibleText(message.content)}</div>
  const title = isUser ? 'Вы' : message.role === 'system' ? 'Инструкция' : model?.name || 'Модель'
  const body = <article className={'message ' + (isUser ? 'question' : 'answer')}>
    <header><strong>{title}</strong><small>{dateTime(message.created,true)}{message.meta.step != null && ' · шаг ' + num(message.meta.step)}</small></header>
    <div className="message-content">
      {message.content ? source ? raw : <Suspense fallback={raw}><RichText text={visibleText(message.content)}/></Suspense> : <small>Ответ не содержит текста.</small>}
    </div>
    {!isUser && <GroundingNotice meta={message.meta}/>}
    {!!message.meta.sources?.length && <Sources entries={message.meta.sources}/>}
    {!isUser && message.meta.output_tokens != null && <AnswerStats compact result={message.meta} backend={model?.meta.backend}/>}
    <div className="row message-tools">
      {!isUser && <Rating id={message.id} score={message.score}/>}
      <CopyButton text={message.content}/>
      {!!message.content && <Button variant="ghost" icon={CodeXml} title={source ? 'Показать форматирование' : 'Исходный текст'} aria-pressed={source} onClick={() => setSource(!source)}/>}
      <Button variant="ghost" icon={GitBranch} title="Создать ветку отсюда" disabled={busy} onClick={() => branch(message,false)}/>
      {isUser && <Button variant="ghost" icon={Pencil} title="Изменить в новой ветке" disabled={busy} onClick={() => branch(message,true)}/>}
      {last && !busy && <>
        <Button variant="ghost" icon={RotateCcw} onClick={() => runAgain('regenerate')}>{isUser ? 'Получить ответ' : 'Повторить'}</Button>
        {!isUser && message.content && <Button variant="ghost" icon={ChevronRight} onClick={() => runAgain('continue')}>Продолжить</Button>}
      </>}
    </div>
  </article>
  return message.meta.superseded ? <details className="previous"><summary>Предыдущий ответ · {dateTime(message.created,true)}</summary>{body}</details> : body
}

export default function Chat() {
  const { state,target,go } = useStudio()
  const models = state.items.filter(trained)
  const [id,version,dataset] = target.split('/')
  const thread = state.chats.find(chat => chat.id === id) || (!id ? state.chats[0] : undefined)
  const model = models.find(m => m.id === (thread?.model || id)) || (thread ? undefined : models[0])
  const knowledge = state.items.find(item => item.kind === 'knowledge' && item.id === id)?.id
  const examples = useQuery<Dict>('documents',dataset && state.items.some(i=>i.kind==='dataset' && i.id===dataset) ?
    {dataset,filters:{split:'test'},limit:1} : null)
  if (examples.loading) return <Page title="Чат"><Loading text="Ищем пример из тестовой части"/></Page>
  if (!models.length) return <Page title="Чат"><Empty icon={Boxes} title="Для первого диалога нужны веса" actions={<>
    <Button variant="primary" onClick={() => go('models')}>Импортировать модель</Button>
    <Button onClick={() => go('create')}>Обучить с нуля</Button>
  </>}>Можно загрузить локальный набор весов, подключить GGUF или выбрать модель после сохранения контрольной точки.</Empty></Page>
  return <Conversation initial={thread} modelId={model?.id || ''} version={version || 'last'} knowledge={knowledge}
    sample={examples.data?.items?.[0]?.messages}/>
}

function Conversation({ initial,modelId,version,knowledge,sample }: {
  initial?:Thread, modelId:string, version:string, knowledge?:string, sample?:{role:string,content:string}[]
}) {
  const { state,go,refresh,submit,target } = useStudio()
  const { run,busy,error } = useAction()
  const [thread,setThread] = useState(initial?.id)
  const [settings,setSettings] = useState<Settings>(() => ({
    name:initial?.name || 'Новый чат', model:modelId, checkpoint:initial?.checkpoint || version,
    knowledge:initial?.knowledge || knowledge || null, options:{ ...defaultGeneration, ...(sample && {temperature:0,max_tokens:12}), ...initial?.options },
  }))
  const [dialog,setDialog] = useState<'history'|'options'|'export'|'edit'|null>(null)
  const [edit,setEdit] = useState({id:'',content:''})
  const [path,setPath] = useState('')
  const example = sample?.find(m=>m.role==='user')?.content || ''
  const reference = sample?.find(m=>m.role==='assistant')?.content
  const [draft,setDraft] = useState(initial ? '' : example)
  const [follow,setFollow] = useState(true)
  const scroll = useRef<HTMLDivElement>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const [sent,setSent] = useState<Job>()
  const task = thread && state.jobs.find(job => job.kind === 'generate' && job.params.chat === thread)
  const current = task || sent
  const streaming = current && active(current)
  const fast = useQuery<Job>('job',streaming ? {id:current.id} : null,220)
  const job = fast.data || current
  const pending = job && active(job)
  const sending = busy || !!pending
  const {data,loading,error:loadError,reload} = useQuery<ChatResult>('chat',thread ? {id:thread} : null)
  const messages = data?.messages || []
  const last = messages.findLast(m => !m.meta.superseded)
  const model = state.items.find(item => item.id === settings.model)
  const hasKnowledge = state.items.some(item => item.kind === 'knowledge')
  const reason = blocked(settings.options.device,state.hardware)
  const knowledgeItem = state.items.find(item => item.id === settings.knowledge)
  const context = settings.options.context || model?.meta.config?.context || 0
  const close = () => setDialog(null)
  const ask = (action:Action = 'send') => run(async () => {
    const prompt = draft.trim()
    if (!model || pending || reason || (action === 'send' && !prompt)) return
    const saved = await api<Thread>(thread ? 'chat_update' : 'chat_create',{id:thread,...settings})
    if (!thread) setThread(saved.id)
    const queued = await submit('generate', 'Ответ · ' + model.name.slice(0,145), {
      chat:saved.id, action, ...(action === 'send' && {prompt}),
    })
    setSent(queued)
    setFollow(true)
    if (action === 'send') setDraft('')
    if (!thread) go('chat',sample ? saved.id+'//'+target.split('/')[2] : saved.id)
  })
  const save = async (next:Settings) => {
    if (thread) {
      await api('chat_update',{id:thread,...next})
      await refresh()
    }
    setSettings(next)
  }
  const branch = (message:Message,toEdit:boolean) => {
    if (toEdit) {
      setEdit({id:message.id,content:message.content})
      setDialog('edit')
    } else fork(message.id)
  }
  const fork = (message:string,content?:string) => run(async () => {
    const next = await api<Thread>('chat_branch',{id:thread,message,content})
    await refresh()
    close()
    go('chat',next.id)
  })
  useEffect(() => {
    if (!job || active(job)) return
    reload()
    if (job.status === 'failed' && job.params.prompt) setDraft(current => current || job.params.prompt)
  },[job?.id,job?.status,reload])
  useEffect(() => {
    if (!data?.chat.name) return
    setSettings(value => value.name === data.chat.name ? value : { ...value,name:data.chat.name })
  },[data?.chat.name])
  useEffect(() => {
    const container = scroll.current
    if (container && follow) container.scrollTop = container.scrollHeight
  },[messages.length,job?.latest?.text,follow])
  useEffect(() => {
    const box = input.current
    if (box) {
      box.style.height = 'auto'
      box.style.height = Math.min(175,box.scrollHeight) + 'px'
    }
  },[draft])
  const unavailable = sending || !!reason || !model
  const title = state.chats.find(chat => chat.id === thread)?.name || settings.name
  return <Page title="Чат" className="chat-page" actions={<>
    <Button icon={History} disabled={!state.chats.length} onClick={() => setDialog('history')}>История</Button>
    <Button icon={Download} disabled={!thread || sending} onClick={() => { setPath(''); setDialog('export') }}>Экспорт</Button>
    <Button icon={Plus} onClick={() => go('chat','new')}>Новый чат</Button>
  </>}>
    <div className="chat-layout">
      <div className="chat-pickers">
        <ItemField label="Модель" kind="model" filter={trained} value={settings.model} disabled={sending} onChange={id => {
          const next = state.items.find(item => item.id === id)
          setSettings({ ...settings, model:id, checkpoint:'last', options:{ ...settings.options,context:0,adapter:true,
            ...(next?.meta.inference_only && {device:'cpu'}) } })
        }}/>
        <CheckpointField model={model} disabled={sending} value={settings.checkpoint} onChange={checkpoint => setSettings({...settings,checkpoint})}/>
        {hasKnowledge && <ItemField label="База знаний" kind="knowledge" optional="Без поиска" disabled={sending} value={settings.knowledge || ''}
          onChange={value => setSettings({...settings,knowledge:value || null})}/>}
        <Button icon={Settings2} title="Настройки диалога" disabled={sending} onClick={() => setDialog('options')}/>
      </div>
      <div ref={scroll} className="conversation" tabIndex={0} role="log" aria-label={title} aria-live="off"
        onScroll={e => {
          const el = e.currentTarget
          setFollow(el.scrollHeight - el.clientHeight - el.scrollTop < 56)
        }}>
        <div className="messages">
          {thread && title!==messages[0]?.content && <div className="thread-heading"><strong>{title}</strong></div>}
          {loading && <Loading/>}
          {loadError && <Notice tone="error">{loadError}</Notice>}
          {!loading && !messages.length && !pending && !loadError && <div className="conversation-empty">
            <MessageSquare/>
            <h2>{model?.name || 'Выберите доступную модель'}</h2>
            {model && <p>{model.meta.backend || 'PyTorch'} · контекст {num(model.meta.config?.context)} токенов</p>}
            {sample && <p>В поле ввода вопрос из тестовой части. Отправьте его и сравните ответ с эталоном.</p>}
            {model && !model.meta.inference_only &&
              <button type="button" className="text-link" onClick={() => go('test',model.id + '/' + settings.checkpoint)}>Посмотреть вероятности токенов<ChevronRight/></button>}
          </div>}
          {reference && messages[0]?.content===example && messages[1]?.role==='assistant' &&
            <details className="starter-answer"><summary>Эталон из тестовой части</summary>
              <span>{reference}</span>
              {messages[1].content.trim() === reference.trim() ? <small className="positive">Первый ответ совпал</small> : <small>Первый ответ отличается</small>}
            </details>}
          {messages.map(msg => <MessageBody key={msg.id} message={msg} last={msg === last} busy={unavailable} runAgain={ask} branch={branch}/>)}
          {pending && job && <>
            {job.params.action === 'send' && <article className="message question"><header><strong>Вы</strong></header>
              <div className="message-content plain-answer">{job.params.prompt}</div>
            </article>}
            <article className="message answer">
              <header><strong>{model?.name}</strong><small role="status">{job.stage || 'Подготовка ответа'}</small></header>
              {job.latest.text ? <div className="plain-answer streaming">{job.latest.text}</div> : <Loading text={job.status === 'queued' ? 'Задача в очереди' : 'Ожидаем первый токен'}/>}
            </article>
          </>}
          {pending && fast.error && <Notice tone="warn">{fast.error}</Notice>}
          {job?.error && <Notice tone="error">{job.error}</Notice>}
          {error && <Notice tone="error">{error}</Notice>}
        </div>
      </div>
      <div className="composer-zone">
        {!follow && <Button className="chat-follow" icon={ArrowDown} title="К последнему ответу" onClick={() => setFollow(true)}/>}
        {reason && <Notice tone="warn">{reason} Измените устройство в настройках диалога.</Notice>}
        {!model && <Notice tone="warn">Исходные веса недоступны. Выберите модель из библиотеки.</Notice>}
        {knowledgeItem && <div className="chat-grounding"><BookOpen/>{knowledgeItem.name}
          <button type="button" className="text-link" onClick={() => go('knowledge', knowledgeItem.id)}>Проверить поиск</button>
        </div>}
        {knowledgeItem && context > 0 && context <= 128 &&
          <small className="warning">Короткий контекст ограничивает длину цитат и ответа. Задайте короткий вопрос.</small>}
        <form className="composer" onSubmit={e => { e.preventDefault(); ask() }}>
          <textarea ref={input} aria-label="Сообщение" maxLength={200000} placeholder="Введите сообщение" value={draft} rows={1}
            onChange={e => setDraft(e.target.value)}
            onKeyDown={e => {
              if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault()
                if (!unavailable) e.currentTarget.form?.querySelector<HTMLButtonElement>('button[type="submit"]')?.click()
              }
            }}/>
          {pending && job ? <Button variant="danger" icon={Square} title="Остановить генерацию" disabled={busy || job.command === 'stop'} onClick={() => run(async () => {
            await api('control',{id:job.id,action:'stop'})
            await refresh()
          })}/> : <Button data-learn="language-send" variant="primary" type="submit" icon={ArrowUp} title="Отправить" busy={busy} disabled={unavailable || !draft.trim()}/>}
        </form>
        <div className="composer-footer">
          <small>{settings.options.device.toUpperCase()} · T {num(settings.options.temperature,2)} · до {tokenCount(settings.options.max_tokens)}</small>
          <small>Shift + Enter для новой строки</small>
        </div>
      </div>
    </div>
    {dialog === 'history' && <HistoryDialog thread={thread} close={close}/>}
    {dialog === 'options' && <OptionsDialog settings={settings} model={model} save={save} close={close}/>}
    {dialog === 'edit' && <Modal title="Изменить в новой ветке" onClose={close}
      actions={<Button variant="primary" icon={GitBranch} busy={busy} disabled={!edit.content.trim()} onClick={() => fork(edit.id,edit.content)}>Создать ветку</Button>}>
      <Field label="Сообщение" hint="Студия скопирует диалог до исправленной реплики. Для повторной генерации нажмите «Получить ответ» в новой ветке.">
        <textarea data-focus rows={6} value={edit.content} onChange={e => setEdit({...edit,content:e.target.value})}/>
      </Field>
    </Modal>}
    {dialog === 'export' && <Modal title="Экспорт диалога" onClose={close}>
      <div className="stack">
        <p>Текст в Markdown или полная история с показателями в JSON сохранится в хранилище студии.</p>
        <div className="row">{['md','json'].map(format => <Button key={format} disabled={busy} icon={Download} onClick={() => run(async () => {
          const result = await api('chat_export',{id:thread,format})
          setPath(result.path)
          await refresh()
        })}>{format === 'md' ? 'Markdown' : 'JSON'}</Button>)}</div>
        {path && <><small className="mono">{path}</small><Reveal label="Показать в проводнике" path={path}/></>}
      </div>
    </Modal>}
  </Page>
}
