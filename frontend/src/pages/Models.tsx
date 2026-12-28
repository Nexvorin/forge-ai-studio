import { useState } from 'react'
import { ArrowRight, Blend, Boxes, Braces, Download, GitBranch, GraduationCap, Import, Link2, MessageSquare, Network, Plus, SlidersHorizontal } from 'lucide-react'
import { ModuleShelf } from '../reforge/projects'
import { RuntimeLink } from '../reforge/RuntimePanel'
import { api, byKind, bytes, dateTime, exportText, num, shortNum, useAction, useStudio, type Item } from '../studio'
import { Button, Empty, Field, JobProgress, Modal, Notice, Page, Panel, PathInput, Readings, Reveal, Toggle } from '../ui'
import { CheckpointField, hasAdapter, RecordActions } from '../modelTools'
import RecordList from '../RecordList'

type Mode = 'import_model' | 'import_myai' | 'link_gguf' | 'import_adapter' | 'export_model'
const kinds: Record<Mode,string> = {
  import_model: 'Импортировать модель', import_myai: 'Импортировать MyAI', link_gguf: 'Подключить GGUF',
  import_adapter: 'Добавить адаптер LoRA', export_model: 'Экспортировать модель',
}
const formats = {
  forge: ['Forge · полный комплект', 'Safetensors, словарь и конфигурация для переноса и генерации. Состояние оптимизатора останется в эксперименте.'],
  pytorch: ['PyTorch · state dict', 'Словарь весов, конфигурация и токенизатор для работы в PyTorch.'],
  transformers: ['Transformers · Hugging Face', 'Нужны RoPE, SwiGLU, RMSNorm, проекции без смещений и совместимый tokenizer.json. Адаптер нужно объединить.'],
  gguf: ['GGUF · llama.cpp', 'Для Llama, Qwen2, Qwen3 и совместимых моделей Forge. Нужны контекст от 64 токенов и ByteLevel BPE в tokenizer.json.'],
  adapter: ['Адаптер LoRA', 'Только adapter.safetensors и adapter.json. Для загрузки нужны те же базовые веса и словарь.'],
}
const summary = (item: Item) => item.meta.draft ? 'Проект' : item.meta.inference_only ? 'GGUF' : hasAdapter(item) ? 'LoRA' : item.meta.job_id ? 'Обучена в студии' : 'Импорт'

function Exchange({ mode, model, checkpoint, initialPath, onClose, onJob }: {
  mode: Mode, model?: Item, checkpoint: string, initialPath: string, onClose: () => void, onJob: (id: string) => void
}) {
  const { state, submit, go, refresh } = useStudio()
  const [name,setName] = useState(() => {
    if (mode === 'import_myai') return 'MyAI · копия'
    if (mode === 'link_gguf') return initialPath.split(/[\\/]/).at(-1)?.replace(/\.gguf$/i,'') || ''
    if (mode === 'import_model') return initialPath.split(/[\\/]/).at(-1) || ''
    return (model!.name + (mode === 'import_adapter' ? ' · LoRA' : ' · экспорт')).slice(0, 160)
  })
  const [path,setPath] = useState(initialPath)
  const [format,setFormat] = useState<keyof typeof formats>('forge')
  const [precision,setPrecision] = useState('fp32')
  const [merge,setMerge] = useState(false)
  const { busy, run, error } = useAction()
  const exporting = mode === 'export_model'
  const adapter = hasAdapter(model)
  const folder = ['import_model','import_adapter'].includes(mode) || (mode === 'import_myai' && !path.endsWith('.pt'))
  const quantized = precision === 'int4' || precision === 'int8'
  const forceMerge = exporting && (format === 'transformers' || format === 'gguf' || quantized) && adapter
  const config = model?.meta.config
  const incompatible = exporting && ((format === 'transformers' && (config?.activation !== 'swiglu' || config?.position !== 'rope' ||
    config?.norm !== 'rmsnorm' || config?.bias)) || (format === 'gguf' && (config?.context < 64 || config?.position !== 'rope' ||
    config?.activation !== 'swiglu' || config?.norm !== 'rmsnorm' || (quantized && (config.width % 32 || config.ffn % 32)))))
  const valid = name.trim() && (exporting || path.trim()) && !incompatible
  const handle = () => run(async () => {
    if (mode === 'link_gguf') {
      const linked = await api<Item>('link_gguf', { path: path.trim(), name: name.trim() })
      await refresh()
      onClose()
      go('models', linked.id)
      return
    }
    const job = await submit(mode, name.trim(), {
      ...(!exporting && { path: path.trim() }),
      ...((exporting || mode === 'import_adapter') && { model: model!.id, checkpoint, merge: forceMerge || (format !== 'adapter' && merge) }),
      ...(exporting && { format, precision }),
    })
    onJob(job.id)
    onClose()
  })
  return <Modal title={kinds[mode]} onClose={onClose} actions={<>
    <Button variant="ghost" onClick={onClose}>Отмена</Button>
    <Button variant="primary" busy={busy} disabled={!valid} onClick={handle}>{exporting ? 'Экспортировать' : mode === 'link_gguf' ? 'Подключить' : 'Импортировать'}</Button>
  </>}>
    <div className="stack">
      {mode === 'import_myai' && <>
        <p>Студия скопирует стабильную версию best.pt и соседний ru.model. Можно указать файл .pt вручную. Исходная папка останется без изменений.</p>
        {state.external?.status === 'running' && <Notice>Сейчас MyAI обучается. Импортируется промежуточная версия. После завершения обучения можно добавить итоговые веса отдельно.</Notice>}
      </>}
      {mode === 'import_model' && <p>Укажите каталог Forge с manifest.json или совместимую модель Transformers с config.json, Safetensors и tokenizer.json. Сторонний код не выполняется.</p>}
      {mode === 'import_model' && <div><Button variant="ghost" className="link" onClick={()=>{onClose();go('models','myai')}}>Импортировать MyAI<ArrowRight/></Button></div>}
      {mode === 'link_gguf' && <p>Файл останется на исходном месте. Генерация через локальный llama.cpp доступна на CPU в чате, на арене и в тестах. Для обучения, экспорта и просмотра слоёв нужны другие веса.</p>}
      {(mode==='link_gguf'||(exporting&&format==='gguf')) && <RuntimeLink conversion={exporting}/>}
      {mode === 'import_adapter' && <p>В папке должны быть adapter.safetensors и adapter.json с описанием адаптера Forge. Студия проверит совместимость с выбранными весами и создаст отдельную модель.</p>}
      {!exporting && <PathInput label={folder ? 'Путь к папке' : 'Путь к файлу'} value={path} kind={folder ? 'folder' : 'file'}
        onChange={next => { setPath(next); if (!name.trim()) setName(next.split(/[\\/]/).at(-1)?.replace(/\.gguf$/i,'').slice(0,160) || '') }}/>}
      <Field label={exporting ? 'Название экспорта' : 'Название модели'}><input value={name} maxLength={160} onChange={e => setName(e.target.value)}/></Field>
      {(exporting || mode === 'import_adapter') && <small>База · {model!.name} · {checkpoint === 'last' ? 'последняя версия' : checkpoint === 'best' ? 'лучшая версия' : checkpoint}</small>}
      {exporting && <>
        <Field label="Формат" hint={formats[format][1]}>
          <select value={format} onChange={e => { setFormat(e.target.value as keyof typeof formats); setPrecision('fp32') }}>
            {Object.entries(formats).filter(([key]) => key !== 'adapter' || adapter).map(([key,[label]]) => <option key={key} value={key}>{label}</option>)}
          </select>
        </Field>
        <Field label="Точность весов"><select value={precision} onChange={e => setPrecision(e.target.value)}>
          <option value="fp32">FP32</option><option value="fp16">FP16</option>{format !== 'gguf' && <option value="bf16">BF16</option>}
          {format === 'forge' && <><option value="int8">INT8 · архив</option><option value="int4">INT4 · архив</option></>}
          {format === 'gguf' && <><option value="int8">Q8_0</option><option value="int4">Q4_0</option></>}
        </select></Field>
        {format === 'gguf' && <Notice>Совместимость словаря проверит llama.cpp. Для собственных словарей надёжнее Forge. Для Q4_0 и Q8_0 ширина матриц должна быть кратна 32.</Notice>}
        {quantized && <Notice tone="warn">{precision === 'int4' ? 'INT4 может заметно изменить ответы.' : 'INT8 уменьшает размер на диске с потерей точности.'} {format === 'forge' && 'При загрузке архив разворачивается в FP32. '}Сохраните исходные веса для обучения.</Notice>}
        {incompatible && <Notice tone="warn">Архитектура не соответствует требованиям выбранного формата.</Notice>}
        <small>Версия сохраняется в хранилище студии. После экспорта движок проверит загрузку и сравнит выходные значения на контрольном входе.</small>
      </>}
      {(mode === 'import_adapter' || (exporting && adapter && format !== 'adapter')) &&
        <Toggle checked={forceMerge || merge} onChange={setMerge} disabled={forceMerge}>Встроить адаптер в отдельную копию весов</Toggle>}
      {error && <Notice tone="error">{error}</Notice>}
    </div>
  </Modal>
}

function ModelInfo({ model, open }: { model: Item, open: (mode: Mode, checkpoint: string) => void }) {
  const { state, go, toast } = useStudio()
  const { run } = useAction()
  const [version,setVersion] = useState('last')
  const { meta } = model
  const config = meta.config || {}
  const token = state.items.find(i => i.id === meta.tokenizer_id)
  const destination = model.id + '/' + version
  const source = state.jobs.find(row => row.id === meta.job_id)
  const sources: {id:string,weight:number}[] = source?.params.sources || meta.sources || []
  return <Panel title={model.name} actions={<RecordActions record={model}/>}>
    <div className="stack">
      <div className="row">
        {meta.draft ? <Button variant="primary" icon={Network} onClick={() => go('create',model.id)}>Открыть конструктор</Button> : <>
          <Button variant="primary" icon={MessageSquare} onClick={() => go('chat',destination)}>Открыть чат</Button>
          <Button icon={Blend} onClick={() => go('test',destination)}>Тестировать</Button>
          {!meta.inference_only && <>
            <Button icon={SlidersHorizontal} onClick={() => go('tune',destination)}>Дообучить</Button>
            <Button icon={GraduationCap} onClick={() => go('distill',model.id)}>Дистилляция</Button>
          </>}
        </>}
      </div>
      {meta.draft && <Notice>Проект хранит архитектуру и настройки. После запуска и первой контрольной точки в библиотеке появится отдельная модель с весами.</Notice>}
      {meta.inference_only && <Notice>Связанный файл GGUF работает через llama.cpp на CPU. Изменение весов и просмотр слоёв недоступны.</Notice>}
      {meta.inference_only && <RuntimeLink/>}
      <CheckpointField model={model} value={version} onChange={setVersion}/>
      <div className="grid2">
        <Readings className="ruled" rows={[
          ['Параметры', num(meta.parameters)], ['Контекст', num(config.context)], ['Размер словаря', num(config.vocab_size)],
          ['Источник',summary(model)], ['Создана',dateTime(model.created)],
        ]}/>
        {!meta.inference_only && <Readings className="ruled" rows={[
          ['Семейство', config.family || 'Transformer'], ['Блоки', num(config.layers)], ['Ширина', num(config.width)],
          ['Головы / KV', num(config.heads) + ' / ' + num(config.kv_heads)], ['Состояние', meta.draft ? 'Без весов' : meta.step == null ? 'Импортированы веса' : 'Последний шаг ' + num(meta.step)],
        ]}/>}
      </div>
      {model.notes && <div className="secondary" style={{ whiteSpace:'pre-wrap' }}>{model.notes}</div>}
      {token && <div>Токенизатор · <button className="text-link" onClick={() => go('tokenizers',token.id)}>{token.name}</button></div>}
      {sources.length > 0 && <div className="row">Данные · {sources.map(s => {
        const data = state.items.find(item => item.id === s.id)
        return data ? <button key={s.id} className="text-link" onClick={() => go('datasets',s.id)}>{data.name}</button> : <span key={s.id}>Удалённый набор</span>
      })}</div>}
      {source && <div className="row">
        <Button onClick={() => go('train',source.id)}>Обучение<ArrowRight/></Button>
        <Button onClick={() => go('experiments',source.id)}>Эксперимент<ArrowRight/></Button>
        <Button icon={GitBranch} onClick={() => go('evolution',source.id)}>Эволюция</Button>
      </div>}
      <hr/>
      {!meta.inference_only && <div className="row">
        {!meta.draft && <>
          <Button data-learn="model-export" icon={Download} onClick={() => open('export_model',version)}>Экспорт</Button>
          {!hasAdapter(model) && <Button icon={Plus} onClick={() => open('import_adapter',version)}>Добавить LoRA</Button>}
        </>}
        <Button variant="ghost" icon={Braces} onClick={() => run(async () => {
          const path = await exportText('forge-config.json',JSON.stringify({ config, train: meta.train || {} },null,2),'application/json')
          if (path) toast('Конфигурация сохранена')
        })}>Сохранить JSON</Button>
      </div>}
      <div className="row"><small className="mono grow">{meta.source_path || model.path}</small><Reveal path={meta.source_path || model.path}/></div>
    </div>
  </Panel>
}

export default function Models() {
  const { state,go,target } = useStudio()
  const entries = byKind(state.items,'model')
  const initial = state.items.find(row => row.id === target)
  const download = initial?.kind === 'download' ? initial : undefined
  const [selected,select] = useState(initial?.kind === 'model' ? initial.id : entries[0]?.id)
  const model = entries.find(item => item.id === selected) || entries[0]
  const [id,setId] = useState('')
  const result = state.jobs.find(row => row.id === id)?.result
  const [dialog,setDialog] = useState<{mode:Mode,checkpoint:string,path:string} | null>(() =>
    target === 'import' ? {mode:'import_model',checkpoint:'last',path:''} : target === 'myai' ? {mode:'import_myai',checkpoint:'last',path:state.external?.path || ''} :
    download ? {mode:'import_model',checkpoint:'last',path:download.path} : null)
  function open(mode:Mode, checkpoint = 'last') {
    setDialog({mode,checkpoint,path:mode === 'import_myai' ? state.external?.path || '' : ''})
  }
  return <Page title="Мои модели" actions={<>
    <Button icon={Link2} onClick={() => open('link_gguf')}>Подключить GGUF</Button>
    <Button icon={Import} onClick={() => open('import_model')}>Импорт</Button>
    <Button variant="primary" icon={Plus} onClick={() => go('create')}>Создать модель</Button>
  </>}>
    <ModuleShelf kind="models"/>
    <h2>Языковые модели</h2>
      {state.external?.available && <div className="split">
      <span className="secondary">MyAI · {state.external?.status === 'running' ? 'внешнее обучение продолжается' : 'понадобятся веса .pt и словарь ru.model'}</span>
      <Button onClick={() => open('import_myai')}>Импортировать MyAI</Button>
    </div>}
    {id && <Panel className="stack">
      <JobProgress id={id}/>
      {result?.verified && <small className="positive">Загрузка проверена{result.max_abs_error != null ? ' · абсолютное отклонение до ' + num(result.max_abs_error,8) +
        ' · относительное ' + num(result.relative_error,8) + ' · допуск ' + num(result.tolerance,8) : ''}</small>}
      {result?.peft?.verified && <small className="positive">Проверено подключение PEFT · {result.peft.family}</small>}
      {result?.peft?.reason && <small>Формат PEFT недоступен. {result.peft.reason}</small>}
      {result?.quantization && typeof result.quantization === 'object' && <Readings rows={[
        ['Размер архива', bytes(result.packed_bytes)], ['Степень сжатия',num(result.compression_ratio,2) + '×'],
        ['Отклонение логитов по L2',num(result.relative_error,6)],
        ['Совпадения первого токена',num(result.argmax_matches) + ' / ' + num(result.probes)],
      ]}/>}
      {result?.verifier && result.file && <div className="stack">
        <Readings rows={[
          ['Проверка',result.verifier],['Формат',result.quantization],['Размер файла',bytes(result.packed_bytes)],
          ['Максимальная разница логарифмов вероятностей',num(result.logprob_max_abs_error,6)],
          ['Совпадения первого токена',num(result.argmax_matches) + ' / ' + num(result.probes)],
        ]}/>
        <Button icon={Link2} onClick={() => setDialog({mode:'link_gguf',checkpoint:'last',path:result.path + '\\' + result.file})}>Подключить готовый GGUF</Button>
      </div>}
    </Panel>}
    {model ? <div className="records">
      <RecordList entries={entries} id={model.id} label="Найти модель" onSelect={item => select(item.id)} details={item =>
        <div className="split"><small>{summary(item)}</small><small>{shortNum(item.meta.parameters)}</small></div>}/>
      <ModelInfo key={model.id} model={model} open={open}/>
    </div> : <Panel><Empty icon={Boxes} title="В библиотеке пока нет моделей"
      actions={<Button icon={Network} onClick={() => go('create')}>Открыть конструктор</Button>}>
      Начните с архитектуры и словаря или импортируйте обученные веса с диска.
    </Empty></Panel>}
    {dialog && <Exchange mode={dialog.mode} model={model} checkpoint={dialog.checkpoint}
      initialPath={dialog.path} onClose={() => setDialog(null)} onJob={setId}/>}
  </Page>
}
