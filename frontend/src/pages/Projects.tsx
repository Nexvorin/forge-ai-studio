import { useState } from 'react'
import { Plus } from 'lucide-react'
import { Button, Page, TabBar } from '../ui'
import { useStudio } from '../studio'
import { CompareRuns, NoProjects, projectList, ProjectRows, trainJob } from '../reforge/projects'

export default function Projects(){
  const {state,go,target}=useStudio()
  const [tab,select]=useState(target==='compare'?'compare':'all')
  const [query,search]=useState('')
  const [filter,choose]=useState('all')
  const items=projectList(state)
  const shown=items.filter(item=>item.name.toLocaleLowerCase().includes(query.toLocaleLowerCase().trim()) &&
    (filter==='all'||(filter==='language' ? !item.kind.includes('_')||item.kind.startsWith('distill_'):item.kind.startsWith(filter+'_'))))
  return <Page title="Проекты" actions={<Button variant="primary" icon={Plus} onClick={()=>go('home')}>Новый проект</Button>}>
    <TabBar label="Проекты" value={tab} onChange={select} tabs={[['all','Все проекты'],['compare','Сравнение запусков']]}/>
    {tab==='compare' ? <CompareRuns jobs={state.jobs.filter(trainJob)}/> :
      !items.length ? <NoProjects/> : <>
        <div className="project-filters">
          <input type="search" value={query} onChange={e=>search(e.target.value)} aria-label="Поиск по названию" placeholder="Поиск по названию"/>
          <select value={filter} onChange={e=>choose(e.target.value)} aria-label="Направление">
            <option value="all">Все направления</option><option value="language">Языковые модели</option>
            <option value="vision">Распознавание</option><option value="imaging">Генерация изображений</option>
          </select>
        </div>
        {shown.length ? <ProjectRows records={shown}/> : <p>Совпадений нет</p>}
      </>}
  </Page>
}
