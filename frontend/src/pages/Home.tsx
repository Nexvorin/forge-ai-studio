import { useEffect, useRef } from 'react'
import { ArrowRight, BookOpen, ChevronRight, Cpu, MemoryStick, Play, ScanLine } from 'lucide-react'
import { bytes, useStudio } from '../studio'
import { Button } from '../ui'
import { CurrentTasks, projectList, ProjectRows } from '../reforge/projects'
import { ModeSwitch } from '../reforge/ModeSwitch'
import '../reforge/home.css'

// Keep only the two immutable, bundled covers alive for this renderer. Repeated
// Home mounts can otherwise refetch and decode the same large WebPs after GC.
// Neither library images nor user-selected files enter this cache.
function cover(path: string) {
  const image = new Image()
  image.decoding = 'async'
  image.src = path
  return image
}
const covers = { fox: cover('/art/fox.webp'), alpine: cover('/art/alpine.webp') }
let coverGrain: ImageData | undefined

function Messages() {
  return <div className="card-art speech-art" aria-hidden="true">
    <svg viewBox="0 0 426 286" focusable="false">
      <defs>
        <linearGradient id="glass" x1="0" x2=".95" y1="0" y2="1">
          <stop stopColor="#f3e7ff"/><stop offset=".14" stopColor="#9574d0"/><stop offset=".47" stopColor="#554187"/>
          <stop offset=".72" stopColor="#7f56c2"/><stop offset=".94" stopColor="#bd8dff"/><stop offset="1" stopColor="#58228a"/>
        </linearGradient>
        <linearGradient id="glass-edge" x1=".7" x2=".1" y1=".9" y2="0">
          <stop stopColor="#f7eaff"/><stop offset=".22" stopColor="#c5a3ff"/><stop offset=".69" stopColor="#c4a8f4"/><stop offset=".95" stopColor="#fff"/>
        </linearGradient>
        <linearGradient id="glass-rear" x1=".8" x2=".3" y1="1" y2="0">
          <stop stopColor="#8055cc"/><stop offset=".54" stopColor="#4a337a"/><stop offset="1" stopColor="#966dcc"/>
        </linearGradient>
        <filter id="soft" x="-35%" y="-70%" width="170%" height="240%"><feGaussianBlur stdDeviation="3.3"/></filter>
        <filter id="shine" x="-120%" y="-120%" width="340%" height="340%"><feGaussianBlur stdDeviation="6.5"/></filter>
      </defs>
      <g className="chat-back">
        <path d="M197 128L346 109Q369 107 369 130V202Q369 222 345 223L347 245Q347 252 338 247L305 226L206 232Q182 234 182 211V149Q182 131 197 128Z" fill="url(#glass-rear)" stroke="#835dce" strokeWidth="2"/>
        <path d="M159 54L286 36Q310 32 310 57L310 122Q309 143 288 145L168 155 140 175L142 79Q142 59 159 54Z" fill="url(#glass)" stroke="url(#glass-edge)" strokeWidth="1.7" opacity=".8"/>
      </g>
      <g className="chat-face">
        <path id="glass-face" d="M118 89L260 74Q289 71 288 100L285 176Q284 202 259 205L159 212L116 244Q107 251 110 240L117 216Q83 218 85 191L90 122Q92 92 118 89Z" fill="url(#glass)" stroke="url(#glass-edge)" strokeWidth="2.2"/>
        <path d="M91 165L95 120Q96 100 117 95L224 81" stroke="#fff" strokeWidth="5" filter="url(#soft)" fill="none" opacity=".58"/>
        <path d="M173 207L255 201Q279 199 281 175" fill="none" stroke="#f9deff" strokeWidth="4" filter="url(#soft)" opacity=".8"/>
        {[0,1,2].map(n=><g key={n} className={'typing typing-'+n}>
          <circle cx={149+n*37} cy={150-n*3} r="14" fill="#d349ff" filter="url(#shine)"/>
          <circle cx={149+n*37} cy={150-n*3} r="9.5" fill="#fff"/>
        </g>)}
      </g>
    </svg>
    <div className="typed"><span>Привет!</span></div>
  </div>
}

function Fox(){
  return <div className="card-art fox" aria-hidden="true">
    <img alt="" src={covers.fox.src} width="1536" height="1024"/>
    <svg viewBox="0 0 426 286" focusable="false">
      <path d="M113 40H84Q79 40 79 46V73M313 40H342Q347 40 347 46V73M113 244H84Q79 244 79 239V211M313 244H342Q347 244 347 239V211"
        stroke="#98ffd4" strokeWidth="5" strokeLinecap="round" fill="none"/>
    </svg>
    <i/><span className="scan"><ScanLine/>Лиса</span>
  </div>
}

function Gallery(){
  const grain=useRef<HTMLCanvasElement>(null)
  useEffect(()=>{
    const canvas=grain.current
    const ctx=canvas?.getContext('2d')
    if(!canvas||!ctx)return
    if(!coverGrain || coverGrain.width!==canvas.width || coverGrain.height!==canvas.height){
      coverGrain=ctx.createImageData(canvas.width,canvas.height)
      const pixels=coverGrain.data
      for(let i=0;i<pixels.length;i+=4){
        const v=Math.floor(Math.random()*204)
        pixels[i]=v+28
        pixels[i+1]=v
        pixels[i+2]=v+60
        pixels[i+3]=255
      }
    }
    ctx.putImageData(coverGrain,0,0)
  },[])
  return <div className="card-art gallery" aria-hidden="true">
    <div className="stack-art">
      <i/><i/>
      <div className="landscape"><img src={covers.alpine.src} alt="" width="1536" height="1024"/>
        <canvas width="186" height="126" ref={grain}/>
      </div>
    </div>
    <svg className="tile-spray" viewBox="0 0 426 286">
      {Array.from({ length:55 },(_,i)=>{
        const x=(i*17%11)*13+23
        const y=(i*13%9)*14+134
        const side=4+i*43%10
        return <rect key={i} x={x} y={y} width={side} height={side}
          fill={['#9b69e6','#deaeff','#6f3fb5','#240f41'][i%4]}
          opacity={y < 186 && x > 66 || (i*23+1)%7>4 ? 0 : (x>60 ? .88 : .43)} style={{animationDelay:(i%11)*.03+'s'}}/>
      })}
    </svg>
  </div>
}

export default function Home() {
  const {state,go,learn,configure} = useStudio()
  const records = projectList(state)
  const gpu = state.hardware.gpus[0]
  const intro = state.interface.intro && !records.length
  const topics = [
    {page:'language',title:'Языковые модели',copy:'Обучите модель отвечать на вопросы',Art:Messages},
    {page:'vision',title:'Распознавание',copy:'Научите модель различать объекты',Art:Fox},
    {page:'imaging',title:'Генерация изображений',copy:'Создавайте картинки по описанию',Art:Gallery},
  ] as const
  return <div className="reforge-home">
    <header className="home-heading">
      <h1>Новый проект</h1>
      <ModeSwitch/>
    </header>
    <div className="project-types" data-learn="directions">
      {topics.map(({page,title,copy,Art})=>
        <button type="button" className={'direction-card '+page} onClick={()=>go(page)} key={page} data-learn={'topic-'+page}>
          <Art/>
          <span className="direction-label"><strong>{title}</strong><span>{copy}</span><ArrowRight/></span>
        </button>)}
    </div>
    <section className="first-training">
      <BookOpen/>
      <div><h2>Первое обучение</h2><p>Научите модель отличать кошек от собак</p></div>
      <Button variant="primary" data-learn="first-lesson" onClick={()=>learn(4)}>Начать урок</Button>
    </section>
    <CurrentTasks/>
    <section className="home-recent">
      <div className="split"><h2>Недавние проекты</h2>
        {records.length>3 && <button className="text-link" onClick={()=>go('projects')}>Все проекты<ChevronRight/></button>}
      </div>
      {!!records.length ? <ProjectRows records={records.slice(0,3)}/> :
        <div className="first-visit">
          <div>
            <strong>{intro ? 'Познакомьтесь со студией' : 'Здесь появятся ваши проекты'}</strong>
            <p>{intro ? 'Узнайте, где добавить данные, запустить обучение и найти модель.' : 'Выберите направление выше или пройдите первый урок.'}</p>
          </div>
          {intro && <div className="row">
            <Button variant="ghost" onClick={()=>configure({intro:false})}>Пропустить</Button>
            <Button icon={Play} onClick={()=>learn(0)}>Показать интерфейс</Button>
          </div>}
        </div>}
    </section>
    <button className="hardware-summary" onClick={()=>go('hardware')} data-learn="home-hardware">
      <span><Cpu/>{state.hardware.cpu.name.replace(/\s+\d+-Core Processor.*/,'')}</span>
      <span><MemoryStick/>{bytes(state.hardware.ram.total)} RAM</span>
      {gpu && <span>{gpu.name} · {bytes(gpu.total)} VRAM</span>}
      <span>{gpu && !gpu.training_blocked && !state.hardware.gpu_blocked ? 'CUDA' : 'CPU'}<ChevronRight/></span>
    </button>
  </div>
}
