import { useState, type DragEvent } from 'react'
import { ArrowRight, BookOpen, Box, FolderOpen, Images, Layers3, Plus, ScanLine, Tags, Upload } from 'lucide-react'
import { active, byKind, num, useAction, useStudio, type Dict, type Item } from '../studio'
import { Button, Field, ItemField, JobProgress, Notice, NumberField, Panel, PathInput, TabBar } from '../ui'
import { useDraft } from '../reforge/useDraft'
import { DemoPhotos, taskNames, type Task } from './Visuals'

type Source = 'files'|'demo'|'library'|'model'
type Props = {initialTask:Task,initialDemo:boolean,selected?:Item,importId:string,setImport:(id:string)=>void,
  choose:(item:Item)=>void,draftKey:string}
const tasks:[Task, typeof Tags, string][] = [
  ['classification', Tags, 'Одна метка на каждое фото'],
  ['detection', ScanLine, 'Рамки вокруг объектов'],
  ['segmentation', Layers3, 'Точные границы и маски'],
]
const instructions:Record<string,string> = {
  folders:'Назовите папки по классам. Например, в папке «Животные» создайте папки «Кошка» и «Собака».',
  coco:'Укажите папку с изображениями и COCO JSON с размерами кадров, категориями и разметкой.',
  yolo:'Укажите папку изображений и папку с classes.txt и одноимёнными TXT. Координаты рамок или полигонов должны быть от 0 до 1.',
  masks:'Укажите папку с classes.txt и одноимёнными PNG размера фотографий. 0 — фон, 1 — первый класс.',
  forge:'Выберите каталог с dataset.json и изображениями, созданный при экспорте из Forge.',
}

export default function Sources({initialTask,initialDemo,importId,setImport,choose,selected,draftKey}:Props){
  const {state,submit,language,expert,toast}=useStudio()
  const {run,busy,error}=useAction()
  const [values,set]=useDraft('vision:source:'+draftKey,()=>({
    task:initialTask,source:(initialDemo?'demo':'files') as Source,format:'folders',
    name:'',paths:[] as string[],annotationPath:'',library:'',modelPath:'',model:'',validation:20,test:10,seed:42,
  }))
  const edit=(changes:Partial<typeof values>)=>set(old=>({...old,...changes}))
  const {task,source,format,paths,annotationPath,validation,test,seed}=values
  const cls=task==='classification'
  const tutorial=draftKey.startsWith('annotate:')&&task==='detection'
  const [drag,dragging]=useState(false)
  const folders = state.items.filter(item=>item.kind==='vision_dataset')
  const hasModels=byKind(state.items,'vision_model').length>0
  const demo=source==='demo', file=source==='files'
  const selectedData=folders.find(item=>item.id===values.library)
  const selectedModel=state.items.find(item=>item.kind==='vision_model'&&item.id===values.model)
  const pending=state.jobs.find(job=>job.id===importId)
  const waiting=busy || !!(pending&&active(pending))
  const name=values.name.trim() || (demo?(cls?'Кошки и собаки':task==='detection'?'Поиск фигур':'Маски фигур'):
    source==='model'?'Модель распознавания':taskNames[task])
  const labels=format!=='folders'&&format!=='forge'
  const ready=source==='library'?!!selectedData:source==='model'?!!selectedModel||!!values.modelPath:
    demo||paths.length>0&&(!labels||!!annotationPath)
  function addPaths(list:string[]){
    const next=[...new Set(list.map(s=>s.trim()).filter(Boolean))]
    if(next.length) edit({paths:next.slice(0,5000),source:'files'})
    if(next.length>5000) toast('Слишком много отдельных файлов. Выберите папку.','error')
  }
  function drop(e:DragEvent<HTMLDivElement>){
    e.preventDefault()
    dragging(false)
    if(!window.forge){toast('Укажите полный путь к папке.','info');return}
    const paths=Array.from(e.dataTransfer.files).map(f=>window.forge!.path(f))
    if(paths.length>5000){toast('Слишком много отдельных файлов. Выберите папку.','error');return}
    addPaths(paths)
  }
  function picker(kind:'folder'|'files'){
    if(window.forge)run(async()=>addPaths(await window.forge!.pick(kind)))
  }
  function start(){
    if(selectedData && source==='library'){choose(selectedData);return}
    if(selectedModel && source==='model'){choose(selectedModel);return}
    run(async()=>{
      const params:Dict=source==='model'?{model_path:values.modelPath}:
        {task,demo,tutorial,paths:demo?[]:paths,annotations:annotationPath,format,language,
          validation:validation/100,test:test/100,seed}
      const job=await submit('vision_import',name,params)
      setImport(job.id)
    })
  }
  const action=<Button icon={ArrowRight} variant="primary" data-learn="vision-import" disabled={!ready||waiting}
    busy={waiting} onClick={start}>{demo?'Подготовить пример':source==='library'?'Открыть набор':source==='model'?'Открыть модель':'Проверить данные'}</Button>
  return <section className="stack v-source">
    <div className="split">
      <TabBar<Source> value={source} onChange={source=>edit({source})} label="Источник изображений" tabs={[
        ['files','С компьютера'],['demo','Учебный пример'],...(folders.length?[['library','Из библиотеки'] as [Source,string]]:[]),
        ['model','Открыть модель'],
      ]}/>
      {selected && <Button onClick={()=>choose(selected)}>Вернуться к набору</Button>}
    </div>
    {(file||demo) && <div className="v-tasks" role="group" aria-label="Задача">
      {tasks.map(([id,Icon,detail])=><button type="button" aria-pressed={task===id} key={id}
        onClick={()=>edit({task:id,format:'folders',annotationPath:''})} disabled={waiting}>
        <Icon/><span><strong>{taskNames[id]}</strong><small>{detail}</small></span>
      </button>)}
    </div>}
    <div className="v-source-grid">
      {file && <Panel title="Добавьте изображения">
        <div className="stack">
          <div className={'v-drop'+(drag?' dragging':'')} onDragOver={e=>{e.preventDefault();dragging(true)}}
            onDragLeave={e=>{if(!e.currentTarget.contains(e.relatedTarget as Node))dragging(false)}} onDrop={drop}>
            <div className="v-drop-icon"><Images/><Upload/></div>
            <h3>{window.forge?'Перетащите папку или фото':'Укажите папку или файл'}</h3>
            <small>JPEG · PNG · WebP · BMP · GIF</small>
            {window.forge && <div className="row">
              <Button icon={FolderOpen} onClick={()=>picker('folder')}>Выбрать папку</Button>
              {format!=='forge' && <Button icon={Plus} variant="ghost" onClick={()=>picker('files')}>Файлы</Button>}
            </div>}
          </div>
          {paths.length>1 ? <div className="stack tight">
            <div className="split"><strong>Выбрано · {num(paths.length)}</strong>
              <Button variant="ghost" onClick={()=>edit({paths:[]})}>Сбросить выбор</Button></div>
            {paths.slice(0,3).map(path=><small className="truncate" key={path} title={path}>{path}</small>)}
          </div>:<Field label="Путь к данным"><input value={paths[0]||''} onChange={e=>edit({paths:e.target.value?[e.target.value]:[]})}
            placeholder="C:\Images" autoComplete="off"/></Field>}
          <Field label="Формат" hint={format==='folders'&&!cls?'Подготовьте разметку после импорта во встроенном редакторе.':instructions[format]}>
            <select value={format} onChange={e=>edit({format:e.target.value,annotationPath:''})}>
              <option value="folders">{cls?'Папки классов':'Без разметки'}</option>
              {!cls && <>
                <option value="coco">COCO JSON</option>
                <option value="yolo">YOLO TXT</option>
                <option value="masks">PNG · Маски</option>
              </>}
              <option value="forge">Forge Vision</option>
            </select>
          </Field>
          {labels && <PathInput label={format==='coco'?'Файл разметки':'Папка разметки'} value={annotationPath}
            kind={format==='coco'?'file':'folder'} onChange={annotationPath=>edit({annotationPath})}/>}
        </div>
      </Panel>}
      {demo && <Panel title={<><BookOpen/>{cls?'Кошки и собаки':task==='detection'?'Поиск фигур':'Маски фигур'}</>}>
        <div className="stack">
          <DemoPhotos task={task}/>
          <p>{cls?'В наборе 24 фотографии кошек и 24 фотографии собак из Wikimedia Commons. Все снимки доступны по CC0.':
            tutorial?'В наборе 48 изображений. Обведите фигуру на первом кадре. На остальных можно свериться с готовой разметкой.':
            'Студия создаст 48 разных изображений с эллипсами и прямоугольниками. Контуры уже размечены, их можно менять.'}</p>
          <small>{cls?'Это небольшой учебный набор. Проверяйте ответы на новых фотографиях. Для более точного старта можно подключить ResNet-18 на следующем шаге.':
            'Это синтетические данные для знакомства с разметкой и обучением. Для своих задач подготовьте реальные примеры.'}</small>
        </div>
      </Panel>}
      {source==='library' && <Panel title="Выберите датасет">
        <ItemField label="Датасет изображений" kind="vision_dataset" value={values.library} onChange={library=>edit({library})}/>
        {selectedData && <p className="v-source-caption">{taskNames[selectedData.meta.task as Task]} · {num(selectedData.meta.count)}</p>}
      </Panel>}
      {source==='model' && <Panel title={<><Box/>Модель распознавания</>}>
        <div className="stack">{hasModels && <ItemField kind="vision_model" label="Из библиотеки"
          optional="Открыть из папки" value={values.model} onChange={model=>edit({model})}/>}
          {!selectedModel && <><PathInput kind="folder" value={values.modelPath} label="Папка модели"
            onChange={modelPath=>edit({modelPath})}/>
            <small>В папке экспорта Forge Vision нужны model.json и model.safetensors.</small></>}
          {selectedModel && <span>{taskNames[selectedModel.meta.task as Task]} · {selectedModel.meta.classes.length} · {selectedModel.meta.architecture}</span>}
        </div>
      </Panel>}
      <Panel title={source==='library'||selectedModel&&source==='model'?'Продолжение проекта':'Новый проект'}>
        <div className="stack">
          {source!=='library' && !(source==='model'&&selectedModel) && <Field label="Название">
            <input maxLength={150} value={values.name} placeholder={name} onChange={e=>edit({name:e.target.value})}/>
          </Field>}
          {(demo || file && format!=='forge') && <>
            <div className="v-distribution">
              <h3>Разделение выборки</h3>
              <div aria-hidden="true"><i style={{flex:Math.max(0,100-validation-test)}}/><i style={{flex:validation}}/><i style={{flex:test}}/></div>
              <div className="split small"><span>Обучение · {num(100-validation-test)}%</span>
                <span>Проверка · {num(validation)}%</span><span>Тест · {num(test)}%</span></div>
            </div>
            <p className="secondary">Студия исключит точные дубликаты. Похожие изображения из одной группы попадут в одну выборку.</p>
            <details className="fold" open={expert||undefined}><summary>Доли и начальное число</summary>
              <div className="stack">
                <div className="grid2">
                  <NumberField label="Проверка, %" min={1} max={45} value={validation} onChange={validation=>edit({validation})}/>
                  <NumberField label="Тест, %" min={0} max={45} value={test} onChange={test=>edit({test})}/>
                </div>
                <NumberField label="Начальное число" min={0} max={2147483647} value={seed} onChange={seed=>edit({seed})}/>
                <small>Проценты приблизительные. У каждого класса остаются примеры для обучения.</small>
              </div>
            </details>
          </>}
          {source==='library' && <p className="secondary">Откройте изображения, проверьте разметку и выберите параметры обучения.</p>}
          {source==='model' && <p className="secondary">Проверьте модель на фото, кадрах видео или изображении с камеры. Камера включается только по вашему запросу.</p>}
          {action}
          {error && <Notice tone="error">{error}</Notice>}
          {importId && <JobProgress id={importId}/>}
        </div>
      </Panel>
    </div>
  </section>
}
