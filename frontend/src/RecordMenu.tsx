import { useEffect, useLayoutEffect, useRef, useState, type MouseEvent } from 'react'
import { Blend, Copy, FilePenLine, GitBranch, ListChecks, MessageSquare, Network, Play, SlidersHorizontal, Star, type LucideIcon } from 'lucide-react'
import { api, setupTarget, useAction, useStudio, type Item, type Job } from './studio'
import { EditDetails } from './ui'
import { mutableModel } from './modelTools'
import './records.css'

type Record = Item | Job
type Position = { x:number,y:number,element:HTMLElement,row:Record }
type Action = [string,LucideIcon,()=>void]

function Menu({ point,close,edit }: {point:Position,close:()=>void,edit:()=>void}) {
  const {go,refresh} = useStudio()
  const {run} = useAction()
  const root = useRef<HTMLDivElement>(null)
  const {row} = point
  const options:Action[] = []
  if ('meta' in row) {
    if (row.meta.draft) options.push(['Открыть конструктор',Network,() => go('create',row.id)])
    else {
      options.push(['Открыть чат',MessageSquare,() => go('chat',row.id)],['Тестировать',Blend,() => go('test',row.id)])
      if (mutableModel(row)) options.push(['Дообучить',SlidersHorizontal,() => go('tune',row.id)])
      if (row.meta.job_id) options.push(['Исходный эксперимент',GitBranch,() => go('experiments',row.meta.job_id)])
    }
  } else {
    if (row.kind === 'train') options.push(
      ['К обучению',Play,() => go('train',row.id)],
      ['Эволюция модели',GitBranch,() => go('evolution',row.id)],
      [row.params.distill_id ? 'Настройки дистилляции' : 'Дублировать',Copy,() => go(...setupTarget(row))],
    )
    if (row.kind === 'generate' && row.params.chat) options.push(['К диалогу',MessageSquare,() => go('chat',row.params.chat)])
    options.push(['Открыть в очереди',ListChecks,() => go('queue',row.id)])
  }
  options.push(
    [row.favorite ? 'Убрать из избранного' : 'В избранное',Star,() => run(async () => {
      await api('update',{id:row.id,favorite:!row.favorite})
      await refresh()
    })],
    ['Название и заметки',FilePenLine,edit],
  )
  useLayoutEffect(() => {
    const menu = root.current!
    menu.style.left = Math.max(8, Math.min(point.x, window.innerWidth-menu.offsetWidth-8)) + 'px'
    menu.style.top = Math.max(8, Math.min(point.y, window.innerHeight-menu.offsetHeight-8)) + 'px'
    menu.querySelector('button')?.focus()
  },[point])
  useEffect(() => {
    const outside = (event:Event) => {
      if (!root.current?.contains(event.target as Node)) close()
    }
    window.addEventListener('pointerdown',outside,true)
    window.addEventListener('scroll',outside,true)
    window.addEventListener('resize',close)
    return () => {
      window.removeEventListener('pointerdown',outside,true)
      window.removeEventListener('scroll',outside,true)
      window.removeEventListener('resize',close)
    }
  },[close])
  return <div ref={root} className="record-menu" role="menu" aria-label={row.name}
    onContextMenu={e => e.preventDefault()}
    onKeyDown={e => {
      if (e.key === 'Escape' || e.key === 'Tab') { e.preventDefault(); close(); return }
      const buttons = Array.from(e.currentTarget.querySelectorAll('button'))
      const i = buttons.indexOf(document.activeElement as HTMLButtonElement)
      const next = e.key === 'ArrowDown' ? (i+1)%buttons.length : e.key === 'ArrowUp' ? (i+buttons.length-1)%buttons.length :
        e.key === 'Home' ? 0 : e.key === 'End' ? buttons.length-1 : -1
      if (next >= 0) { e.preventDefault(); buttons[next]?.focus() }
    }}>
    {options.map(([label,Icon,action]) => <button role="menuitem" tabIndex={-1} key={label}
      onClick={() => { close(); action() }}><Icon/>{label}</button>)}
  </div>
}

export function useRecordMenu() {
  const [position,setPosition] = useState<Position>()
  const [editing,setEditing] = useState<Record>()
  const close = () => {
    setPosition(undefined)
    position?.element.focus({preventScroll:true})
  }
  const show = (event:MouseEvent<HTMLElement>,row:Record) => {
    event.preventDefault()
    const box = event.currentTarget.getBoundingClientRect()
    const pointer = Boolean(event.clientX || event.clientY)
    setPosition({x:pointer ? event.clientX : box.left+12,y:pointer ? event.clientY : box.top+box.height/2,element:event.currentTarget,row})
  }
  const menu = <>
    {position && <Menu point={position} close={close} edit={() => setEditing(position.row)}/>}
    {editing && <EditDetails record={editing} onClose={() => setEditing(undefined)}/>}
  </>
  return {menu,show}
}
