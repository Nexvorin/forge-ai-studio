import { useState, type ReactNode } from 'react'
import { Star } from 'lucide-react'
import { Button, Empty } from './ui'
import type { Item, Job } from './studio'
import './records.css'
import { useRecordMenu } from './RecordMenu'

type Entry = Item | Job
export default function RecordList<T extends Entry>({ entries, id, onSelect, details, label, children }: {
  entries: T[], id: string, onSelect: (entry:T) => void, details: (entry:T) => ReactNode, label:string, children?: ReactNode
}) {
  const [query,setQuery] = useState('')
  const [favorite,setFavorite] = useState(false)
  const {menu,show} = useRecordMenu()
  const list = entries.filter(row => (!favorite || row.favorite) && [row.name,row.notes,...row.tags].join(' ').toLowerCase().includes(query.trim().toLowerCase()))
  return <div>
    <div className="record-tools">
      <input aria-label={label} type="search" placeholder="Название, метка или заметка" value={query} onChange={e => setQuery(e.target.value)}/>
      <Button icon={Star} aria-pressed={favorite} title="Только избранные" onClick={() => setFavorite(!favorite)}/>
      {children}
    </div>
    <div className="record-list">{list.map(entry => <button type="button" className="record-entry" key={entry.id} aria-pressed={id === entry.id}
      aria-haspopup="menu" onContextMenu={e => show(e,entry)} onClick={() => onSelect(entry)}>
      <div className="split"><strong>{entry.name}</strong>{entry.favorite && <Star className="accent" aria-label="В избранном"/>}</div>
      {details(entry)}
      {entry.tags.length > 0 && <small>{entry.tags.join(' · ')}</small>}
    </button>)}</div>
    {!list.length && <Empty title="Ничего не найдено" actions={<Button onClick={() => { setQuery(''); setFavorite(false) }}>Сбросить поиск</Button>}/>}
    {menu}
  </div>
}
