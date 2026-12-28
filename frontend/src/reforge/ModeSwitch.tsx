import { useStudio } from '../studio'

export function ModeSwitch(){
  const {expert, setExpert} = useStudio()
  return <div className="mode-switch" role="group" aria-label="Режим работы" data-learn="mode">
    <button type="button" aria-pressed={!expert} onClick={()=>setExpert(false)}>Простой</button>
    <button type="button" aria-pressed={expert} onClick={()=>setExpert(true)}>Профи</button>
  </div>
}
