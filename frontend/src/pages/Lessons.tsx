import { useState } from 'react'
import { ArrowRight, BookOpen, Boxes, ChartNoAxesCombined, CircleCheck, FolderOutput, Haze, Layers3, MessageSquare, PawPrint, PencilRuler, Play, ShieldCheck, TextSearch } from 'lucide-react'
import { useStudio } from '../studio'
import { Button, Page } from '../ui'
import { lessons } from '../reforge/lessons'
import '../reforge/lessons.css'

const icons=[BookOpen,Boxes,TextSearch,MessageSquare,PawPrint,PencilRuler,Haze,Layers3,ChartNoAxesCombined,ShieldCheck,FolderOutput]
export default function Lessons(){
  const {state,learn,target}=useStudio()
  const [selected,choose]=useState(Math.min(10,Math.max(1,Number(target)||1)))
  const all=lessons(state)
  const lesson=all[selected]
  const Icon=icons[selected]
  const done=state.interface.completed
  return <Page title="Уроки" actions={<Button icon={Play} onClick={()=>learn(0)}>Показать интерфейс</Button>}>
    <div className="lesson-workspace">
      <nav className="panel lesson-list" aria-label="Учебный план">
        <div className="split"><strong>Ваш прогресс</strong><small>{done.length} из 10</small></div>
        <progress value={done.length} max={10} aria-label="Пройдено уроков"/>
        {all.slice(1).map((entry,index)=>{
          const n=index+1
          return <button type="button" className="lesson-item" key={n} onClick={()=>choose(n)} aria-pressed={selected===n}>
            <span>{done.includes(n)?<CircleCheck/>:n}</span>{entry.title}
          </button>
        })}
      </nav>
      <article className="panel lesson-description">
        <div className="lesson-art"><Icon/><span>Урок {selected}</span></div>
        <h2>{lesson.title}</h2>
        <p>{lesson.goal}</p>
        <h3>Что понадобится</h3><p>{lesson.resources}</p>
        <h3>План урока</h3>
        <ol>{lesson.steps.map((step,i)=><li key={i}>{step.instruction}</li>)}</ol>
        <h3>Ожидаемый результат</h3><p>{lesson.expected}</p>
        <div className="lesson-tip"><strong>Обратите внимание</strong><p>{lesson.tip}</p></div>
        <div className="row">
          {lesson.prerequisite ? <Button variant="primary" onClick={()=>choose(lesson.prerequisite!)}>Сначала пройдите урок {lesson.prerequisite}<ArrowRight/></Button> :
            <Button variant="primary" onClick={()=>learn(selected)}>{done.includes(selected)?'Пройти ещё раз':'Начать урок'}<ArrowRight/></Button>}
        </div>
      </article>
    </div>
  </Page>
}
