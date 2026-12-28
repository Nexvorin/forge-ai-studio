import { useState } from 'react'
import { num, useQuery, type Dict } from './studio'
import { Button, CopyButton, Loading, Notice } from './ui'
import './corpus.css'

export default function TokenView({ tokenizer, text, name }: { tokenizer: string, text: string, name?: string }) {
  const { data, error, loading } = useQuery<Dict>('inspect_tokenizer', tokenizer && text ? { tokenizer, text: text.slice(0, 65536) } : null, 0, 300)
  const [limit, setLimit] = useState(256)
  if (loading) return <Loading text="Разбиваем на токены"/>
  if (error) return <Notice tone="error">{error}</Notice>
  if (!data) return null
  return <section className="stack token-view">
    {name && <h3>{name}</h3>}
    {text.length > 65536 && <small>Разобраны первые 65 536 символов</small>}
    <div className="summary-values">
      <span>Токены <b>{num(data.count)}</b></span><span>Символов на токен <b>{num(data.chars_per_token, 2)}</b></span>
      <span>Словарь <b>{num(data.vocab_size)}</b></span>
    </div>
    <div className="tokens" tabIndex={0} role="region" aria-label="Токены и идентификаторы">
      {(data.display_pieces || data.pieces).slice(0, limit).map((piece: string, i: number) =>
        <span key={i} title={'Позиция ' + (i + 1) + ' · ID ' + data.ids[i] + ' · ' + data.pieces[i]}>{piece.replaceAll(' ', '␣').replaceAll('\n', '\\n')}<small>{data.ids[i]}</small></span>)}
    </div>
    {data.count > limit && <Button onClick={() => setLimit(limit + 256)}>Ещё {Math.min(data.count - limit, 256)} токенов</Button>}
    {data.display_pieces?.slice(0,limit).some((s:string) => s.includes('\\x')) &&
      <small>Запись <code>\xNN</code> показывает байт. Один символ UTF-8 может занимать части нескольких токенов.</small>}
    <div className="split"><span className={data.reversible ? 'positive' : 'warning'}>
      {data.reversible ? 'Исходный текст восстановлен точно' : 'Восстановленный текст отличается'}
    </span><CopyButton text={data.ids.join(', ')} label="ID токенов"/></div>
    {!data.reversible && <div className="sample-text">{data.decoded}</div>}
  </section>
}
