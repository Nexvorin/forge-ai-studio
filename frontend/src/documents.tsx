import { useState } from 'react'
import { Check, Pencil, Plus, X } from 'lucide-react'
import TokenView from './TokenView'
import { num, useQuery, useStudio, type Dict } from './studio'
import { CopyButton, Button, Empty, Field, ItemField, Loading, Modal, Notice, Reveal } from './ui'

export type Doc = {
  id: number, text: string, kind: 'text'|'chat'|'preference',
  messages: { role: string, content: string }[], rejected?: string, source: string, position: number,
  language: string, chars: number, words: number, flags: string[], split: 'train'|'val'|'test', origin?: Dict,
}
export type DocumentList = { total: number, offset: number, items: Doc[] }
export const splits = { train: 'Обучение', val: 'Проверка', test: 'Тест' }
export const kinds = { text: 'Текст', chat: 'Диалог', preference: 'Предпочтения' }
const flags: Record<string,string> = { email: 'Электронная почта', secret: 'Возможный секрет', phone: 'Телефон', damaged: 'Повреждённый текст' }
const roles: Record<string,string> = { user: 'Пользователь', assistant: 'Ассистент', system: 'Система' }

function Editor({ doc, save }: { doc: Doc, save: (edit: Dict) => void }) {
  const [text, setText] = useState(doc.text)
  const [messages, setMessages] = useState(doc.messages)
  const [rejected, setRejected] = useState(doc.rejected || '')
  const chat = doc.kind !== 'text'
  const valid = chat ? messages.length > 0 && messages.every(m => m.content.trim()) &&
    (doc.kind !== 'preference' || (rejected.trim() && messages.at(-1)?.role === 'assistant')) : Boolean(text.trim())
  function update(index: number, field: string, value: string) {
    setMessages(messages.map((m, i) => i === index ? { ...m, [field]: value } : m))
  }
  return <div className="stack">
    {chat ? <>
      {messages.map((message, i) => <div className="stack tight" key={i}>
        <div className="split"><select className="short-select" aria-label={'Роль ' + (i + 1)} value={message.role} onChange={e => update(i, 'role', e.target.value)}>
          {Object.entries(roles).map(([key, value]) => <option value={key} key={key}>{value}</option>)}
        </select><Button variant="ghost" icon={X} title="Убрать реплику" onClick={() => setMessages(messages.filter((_, n) => n !== i))}/></div>
        <textarea rows={3} value={message.content} aria-label={'Реплика ' + (i + 1)} onChange={e => update(i, 'content', e.target.value)}/>
      </div>)}
      <Button icon={Plus} onClick={() => setMessages([...messages, { role: messages.at(-1)?.role === 'user' ? 'assistant' : 'user', content: '' }])}>Добавить реплику</Button>
    </> : <Field label="Текст документа"><textarea rows={10} value={text} onChange={e => setText(e.target.value)}/></Field>}
    {doc.kind === 'preference' && <Field label="Нежелательный ответ" hint="Завершите диалог предпочтительным ответом ассистента. Здесь укажите второй вариант."><textarea value={rejected} onChange={e => setRejected(e.target.value)}/></Field>}
    <Button icon={Check} variant="primary" disabled={!valid} onClick={() => save({ id: doc.id, ...(chat ? { messages } : { text }), ...(doc.kind === 'preference' ? { rejected } : {}) })}>
      Записать в новую версию
    </Button>
  </div>
}

export function DocumentModal({ dataset, id, onClose, onEdit, approve }: {
  dataset: string, id: number, onClose: () => void, onEdit?: (edit: Dict) => void, approve?: () => void,
}) {
  const { state } = useStudio()
  const { data, loading, error } = useQuery<DocumentList>('documents', { dataset, filters: { id } })
  const [editing, setEditing] = useState(false)
  const [tokenizer, setTokenizer] = useState('')
  const doc = data?.items[0]
  const tokens = useQuery<Dict>('inspect_document', tokenizer && doc ? {dataset,id,tokenizer} : null)
  return <Modal title={'Документ ' + id} onClose={onClose} className="wide" actions={doc && <>
    <CopyButton text={doc.text} label="Скопировать"/>
    {onEdit && <Button icon={Pencil} onClick={() => setEditing(!editing)}>{editing ? 'Отменить правки' : 'Исправить'}</Button>}
    {approve && !editing && <Button variant="primary" icon={Check} onClick={approve}>Выбрать для одобрения</Button>}
  </>}>
    {loading && <Loading/>}
    {error && <Notice tone="error">{error}</Notice>}
    {!loading && !error && !doc && <Empty title="Документ не найден"/>}
    {doc && <div className="stack">
      <div className="summary-values"><span>{kinds[doc.kind]}</span><span>{splits[doc.split]}</span>
        <span>{num(doc.chars)} символов</span><span>{num(doc.words)} слов</span></div>
      {doc.flags.length > 0 && <Notice tone="warn">{doc.flags.map(f => flags[f] || f).join(', ')}</Notice>}
      {doc.origin && <Notice>Синтетический материал · {doc.origin.model} · документ {doc.origin.source_id}
        {doc.origin.verification && <div>
          {doc.origin.verification.independent ? 'Проверка' : 'Самопроверка модели'} · {doc.origin.verification.supported === true ?
            'источник подтверждает ответ' : doc.origin.verification.supported === false ? 'подтверждение не найдено' : 'нет заключения'}.
          {' '}{doc.origin.verification.reason}
        </div>}</Notice>}
      {editing && onEdit ? <Editor doc={doc} save={onEdit}/> : <>
        {doc.messages.length > 0 ? doc.messages.map((message, i) => <div key={i}>
          <h3>{roles[message.role]}</h3><div className="doc-body">{message.content}</div>
        </div>) : <div className="doc-body">{doc.text}</div>}
        {doc.rejected && <div><h3>Нежелательный ответ</h3><div className="doc-body">{doc.rejected}</div></div>}
        <div className="row"><small className="grow">{doc.source} · запись {doc.position}</small>
          <CopyButton text={doc.source} label="Путь"/>{window.forge && <Reveal path={doc.source}/>}
        </div>
        {state.items.some(i => i.kind === 'tokenizer') && <><hr/>
          <ItemField label="Проверить разбиение текста" optional="Выберите токенизатор" kind="tokenizer" value={tokenizer} onChange={setTokenizer}/>
          {tokens.error && <Notice tone="error">{tokens.error}</Notice>}
          {tokens.data && <div className="summary-values">
            <span>Для обучения, включая конец текста <b>{num(tokens.data.count)}</b></span>
            {doc.kind !== 'text' && <>
              <span>Вход <b>{num(tokens.data.prompt_tokens)}</b></span>
              <span>Ответы для SFT <b>{num(tokens.data.answer_tokens)}</b></span>
            </>}
          </div>}
          <TokenView tokenizer={tokenizer} text={doc.text} name={doc.kind !== 'text' ? 'Разбиение отображаемого текста' : undefined}/>
        </>}
      </>}
    </div>}
  </Modal>
}
