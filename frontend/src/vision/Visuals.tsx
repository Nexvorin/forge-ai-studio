import { useState } from 'react'
import { ArrowDownToLine, ChartNoAxesCombined, Expand, ImageOff, Scan } from 'lucide-react'
import { num, useAction, useQuery, useStudio, type Dict, type Item } from '../studio'
import { Button, Empty, JobProgress, Modal, Notice, Panel, Readings } from '../ui'
import { useDraft } from '../reforge/useDraft'

export type Task = 'classification' | 'detection' | 'segmentation'
export const taskNames: Record<Task,string> = {
  classification:'Классификация', detection:'Обнаружение объектов', segmentation:'Сегментация',
}
export const splitNames: Record<string,string> = { train:'Обучение', validation:'Проверка', test:'Тест' }
export const palette = ['#a058f7','#19c790','#ed9a34','#42a2ff','#f95691','#07bacf','#cac64d','#ca7f54']
export const paint = (index:number)=>palette[index%palette.length]
export const percent = (value:number) => Number.isFinite(value) ? num(value*100,1)+'%' : '—'
export type Detection = {label:number, box:number[], score:number}
export type Prediction = {task:Task, classes:string[], probabilities?:number[], detections?:Detection[], areas?:number[], overlay?:string}
export type Result = {image?:string, name:string, prediction:Prediction, expected?:number|null, index?:number}
type FrameProps = { image:string, result:Prediction, alt:string, compact?:boolean }

function Frame({image,result,alt,compact}:FrameProps){
  return <div className={'v-frame'+(compact && result.task==='classification'?' v-crop':'')}>
    <img alt={alt} src={image}/>
    {result.overlay && <img className="v-mask-overlay" alt="" src={result.overlay}/>}
    {result.detections?.map(({label,box:[x,y,x2,y2],score},i)=>(
      <div key={i} className="v-detected" style={{left:x*100+'%',top:y*100+'%',width:(x2-x)*100+'%',height:(y2-y)*100+'%',
        borderColor:paint(label)}} title={result.classes[label]+' · '+percent(score)}>
        <span style={{background:paint(label)}}>{num(i+1)}</span>
      </div>
    ))}
  </div>
}

export function Odds({result}:{result:Prediction}){
  const values = result.probabilities || result.areas || []
  const ranked = values.map((value,i)=>({i,value})).sort((a,b)=>b.value-a.value)
  const [all,setAll] = useState(false)
  const boxes = result.detections
  if (boxes) return boxes.length ? <div className="v-pred-list">
    {boxes.map(({label,score},i)=><div className="split" key={i}>
      <span className="row"><i style={{background:paint(label)}}/>{i+1} · {result.classes[label]}</span>
      <strong>{percent(score)}</strong>
    </div>)}
  </div> : <Empty icon={Scan} title="Объектов выше порога нет">Уменьшите порог и повторите проверку.</Empty>
  return <div className="v-odds">
    {result.areas && <small>Доля площади изображения</small>}
    {ranked.slice(0,all?undefined:4).map(({i,value},index)=><div key={i}>
      <div className="split"><strong>{result.classes[i]}</strong><strong>{percent(value)}</strong></div>
      <div className="v-bar" aria-hidden="true"><div style={{width:value*100+'%',
        background:result.areas?paint(i):index?'var(--secondary)':'var(--shine)'}}/></div>
    </div>)}
    {ranked.length>4 && <button className="text-link" type="button" onClick={()=>setAll(!all)}>
      {all?'Свернуть':'Все классы'} · {ranked.length}
    </button>}
  </div>
}

export function Example({sample, compact=false, image}:{sample:Result,compact?:boolean,image?:string}){
  const [full,show] = useState(false)
  const photo = image || sample.image
  const p = sample.prediction
  const frame = photo ? <Frame image={photo} result={p} alt={sample.name}/> : null
  return <div className={'v-example'+(compact?' compact':'')}>
    {photo ? <button type="button" className="v-photo" title="Открыть изображение" onClick={()=>show(true)}>
      <Frame image={photo} result={p} alt={sample.name} compact={compact}/>
      <Expand/>
    </button> : <Empty icon={ImageOff} title="Изображение недоступно"/>}
    <Odds result={p}/>
    {!compact && sample.expected!=null && <p className="muted">Верный ответ · {p.classes[sample.expected]}</p>}
    {full && <Modal title={sample.name} className="wide" onClose={()=>show(false)}>
      <div className="v-full">{frame}</div>
      {sample.expected!=null && <p>Верный ответ · {p.classes[sample.expected]}</p>}
    </Modal>}
  </div>
}

export function Scores({metrics,classes,task}:{metrics:Dict,classes:string[],task:Task}){
  const rows:[string,string][] = [
    ['accuracy','Accuracy'],['precision','Precision'],['recall','Recall'],['f1','F1'],
    ['map50','mAP@0.50'],['map','mAP@0.50–0.95'],['iou',task==='detection'?'IoU':'mIoU'],
  ]
  const labels = task==='segmentation'?['Фон',...classes]:task==='detection'?[...classes,'Фон']:classes
  const matrix:number[][]=metrics.confusion || []
  return <Panel title={<><ChartNoAxesCombined/>Показатели качества</>}>
    <div className="v-score-grid">
      <div className="stack">
        <Readings rows={[
          ['Изображений',num(metrics.evaluated)], ['Ошибка',num(metrics.val_loss,5)],
          ...rows.filter(([key])=>Number.isFinite(metrics[key])).map(([key,title])=>[title,percent(metrics[key])] as [string,string]),
        ]}/>
        <small>Precision показывает, как часто верны выбранные метки. Recall показывает, какую долю нужных объектов удалось найти. F1 объединяет эти оценки.</small>
        {task==='detection' && <small>mAP усредняет точность по классам при разных порогах уверенности. IoU измеряет совпадение найденных и верных рамок.</small>}
        {task==='segmentation' && <small>mIoU усредняет совпадение масок по классам без фона. Accuracy учитывает все пиксели.</small>}
      </div>
      <div className="stack tight">
        <h3>Матрица ошибок</h3>
        <small>По строкам — верные метки, по столбцам — ответы модели. На диагонали совпадения.</small>
        <div className="table-wrap v-confusion" tabIndex={0} role="region" aria-label="Матрица ошибок">
          <table>
            <thead><tr><th scope="col">Класс</th>{labels.map((v,i)=><th key={i} scope="col">{v}</th>)}</tr></thead>
            <tbody>{matrix.map((row,i)=><tr key={i}>
              <th scope="row">{labels[i]}</th>{row.map((v,j)=><td key={j} className={v>0?(i===j?'v-right':'v-wrong'):''}>{num(v)}</td>)}
            </tr>)}</tbody>
          </table>
        </div>
      </div>
    </div>
  </Panel>
}

export function ExportControls({item}:{item:Item}){
  const {submit} = useStudio()
  const {run,busy,error} = useAction()
  const [jobId,setJob] = useDraft('vision:export:'+item.id,'')
  const [format,setFormat]=useState('forge')
  const model = item.kind==='vision_model'
  return <div className="stack tight">
    <div className="row v-exports">
      {!model && <select aria-label="Формат экспорта" value={format} onChange={e=>setFormat(e.target.value)}>
        <option value="forge">Forge Vision</option>
        {item.meta.task!=='classification' && <>
          <option value="coco">COCO JSON</option>
          <option value="yolo">YOLO TXT</option>
          <option value="masks">PNG · Маски</option>
        </>}
      </select>}
      <Button icon={ArrowDownToLine} busy={busy} data-learn={model?'vision-export':'vision-data-export'}
        onClick={()=>run(async()=>{
          const job=await submit('vision_export',item.name.slice(0,145)+' · '+(model?'Safetensors':format),
            model?{model:item.id}:{dataset:item.id,format})
          setJob(job.id)
        })}>{model?'Экспортировать модель':'Экспортировать набор'}</Button>
    </div>
    {error && <Notice tone="error">{error}</Notice>}
    {jobId && <JobProgress id={jobId} action={file=><span>{file.name}</span>}/>}
  </div>
}

export function DemoPhotos({task}:{task:Task}){
  const {data} = useQuery<{images:string[]}>('vision_example',{task})
  return <div className="v-duo" aria-hidden="true">{data?.images.map((url,i)=><img key={i} alt="" src={url}/>)}</div>
}
