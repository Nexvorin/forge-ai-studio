import { useCallback, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { BookOpen, Check, ChevronDown, ChevronUp, Crosshair, X } from 'lucide-react'
import { useStudio, type Job } from '../studio'
import { Button } from '../ui'
import { lessons } from './lessons'
import './lessons.css'

export function LessonCoach({number,close}:{number:number,close:()=>void}){
  const {state,go,configure}=useStudio()
  const [index,setIndex]=useState(0)
  const [small,minimize]=useState(false)
  const [wrong,markWrong]=useState(false)
  const [armed,setArmed]=useState<{index:number,id?:string}|null>(null)
  const recentExport=useRef<string|null>(null)
  const [host,setHost]=useState<HTMLElement|null>(null)
  const completed=useRef(false)
  const current=lessons(state)[number]
  const [start]=useState(()=>({page:current.page,target:current.target}))
  const step=current.steps[index]
  const advance=useCallback(()=>{
    setIndex(v=>v===index?v+1:v)
    markWrong(false)
  },[index])
  useEffect(()=>{
    setHost(document.querySelector('.workspace'))
    go(start.page,start.target)
  },[go,start])

  const match=step?.job && armed?.index===index && state.jobs.find(j=>j.id===armed.id)
  useEffect(()=>{ if(match && match.status==='completed') {
    if (match.kind==='export_model') recentExport.current=match.id
    advance()
  } },[match,advance])
  useEffect(()=>{
    if(!step){
      if(!completed.current && number && !state.interface.completed.includes(number)) {
        completed.current=true
        void configure({completed:[...state.interface.completed,number]})
      }
      return
    }
    const selector='[data-learn="'+step.marker+'"]'+
      (step.marker==='completed-export'&&recentExport.current?'[data-job="'+recentExport.current+'"]':'')
    let lit:Element|null=null
    const update=()=>{
      const next=[...document.querySelectorAll<HTMLElement>(selector)].find(el=>el.offsetWidth>0) || null
      if(next===lit)return
      lit?.classList.remove('lesson-focus')
      lit=next
      if(!lit)return
      lit.classList.add('lesson-focus')
      if (!step.test) lit.scrollIntoView({block:'nearest',inline:'nearest'})
    }
    const observer=new MutationObserver(update)
    observer.observe(document.body,{childList:true,subtree:true})
    window.addEventListener('resize',update)
    update()
    function clicked(e:MouseEvent){
      if (!(e.target instanceof Element) || !e.target.closest(selector) ||
          e.target.closest('button:disabled, [aria-disabled="true"]')) return
      if(step.job)setArmed({index})
      else if(!step.signal && !step.test)advance()
    }
    function observed(e:Event){
      const signal=(e as CustomEvent).detail
      if((step.signal && signal===step.signal) || (step.marker==='vision-draw' && signal==='vision-drawn'))advance()
    }
    // Work submitted by another window or a pending pipeline must not finish a lesson.
    function submitted(e:Event) {
      const job=(e as CustomEvent<Job>).detail
      if(step.job==='imaging_lora' ? job.kind!=='imaging_train'||job.params.mode!=='lora' : job.kind!==step.job)return
      setArmed(prev=>prev?.index===index && !prev.id?{index,id:job.id}:prev)
    }
    document.addEventListener('click',clicked,true)
    window.addEventListener('forge-submitted',submitted)
    window.addEventListener('forge-learn',observed)
    return ()=>{
      observer.disconnect()
      window.removeEventListener('resize',update)
      lit?.classList.remove('lesson-focus')
      document.removeEventListener('click',clicked,true)
      window.removeEventListener('forge-learn',observed)
      window.removeEventListener('forge-submitted',submitted)
    }
  },[index,step?.marker,number,advance,configure])
  function locate(){
    const el=document.querySelector<HTMLElement>('.lesson-focus')
    if(el){el.scrollIntoView({block:'center',inline:'nearest'});el.focus({preventScroll:true})}
    else if(step.marker.startsWith('nav-') && window.innerWidth<=760){
      document.querySelector<HTMLButtonElement>('.appbar .mobile-menu')?.click()
    }
    else if(!number && step.route)go(step.route)
    else go(start.page,start.target)
  }
  if(!host)return null
  return createPortal(<aside className={'lesson-coach'+(small?' min':'')} aria-label="Помощник урока">
    <div className="coach-row">
      <BookOpen/>
      <div className="coach-title">
        <strong>{number ? 'Урок '+number+' · ':''}{current.title}</strong>
        <span>{step ? (index+1)+' / '+current.steps.length : 'Готово'}</span>
      </div>
      {step && !step.test && !small && <Button variant="ghost" icon={Crosshair} title="Показать нужный элемент" onClick={locate}/>}
      <Button variant="ghost" title={small?'Развернуть подсказку':'Свернуть подсказку'} icon={small?ChevronDown:ChevronUp} onClick={()=>minimize(!small)}/>
      <Button variant="ghost" title="Закрыть урок" icon={X} onClick={close}/>
    </div>
    {!small && <div className="coach-step" aria-live="polite">
      {step ? <>
        <p>{step.instruction}</p>
        {match && <span className={match.status==='failed'?'negative':'accent'}>{match.error||match.stage}</span>}
        {step.test && <div className="row">{step.test.slice(0,2).map((text,n)=><Button key={n}
          onClick={()=>n===step.test![2]?advance():markWrong(true)}>{text}</Button>)}</div>}
        {wrong && <span className="warning">{current.tip}</span>}
      </> : <>
        <p><Check/>{current.expected} {current.tip}</p>
        <Button onClick={()=>{close();go('lessons',String(number||1))}}>К урокам</Button>
        <Button variant="primary" onClick={close}>Завершить</Button>
      </>}
    </div>}
  </aside>,host)
}
