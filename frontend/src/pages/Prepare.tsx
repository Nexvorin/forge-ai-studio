import { useState } from 'react'
import { PipelineDialog } from '../Pipeline'
import { GuidedSetup } from '../reforge/GuidedLanguage'
import { ArrowRight, Database as DatabaseIcon, Files, FolderOpen, FolderPlus, ListFilter, ScanText, Search } from 'lucide-react'
import { api, bytes, num, useAction, useStudio, type Dict, type Schedule } from '../studio'
import { Button, Empty, Field, JobProgress, Notice, NumberField, Page, Panel, Readings, Toggle } from '../ui'
import { ScheduleFields } from '../runs'
import '../corpus.css'

const defaults: Dict = { encoding: 'auto', normalize: 'NFC', clean: true, html: true, dedup: true, near_dedup: true,
  remove_repeated_lines: false, min_chars: 1, quality: false, language: 'all', privacy: 'flag', split: 'document',
  val_pct: 5, test_pct: 5, seed: 42, mapping: {}, sample: 8 }

const mapping = {
  text: 'Текст', question: 'Вопрос или инструкция', answer: 'Ответ', system: 'Системная инструкция',
  messages: 'Диалог', role: 'Роль в диалоге', content: 'Текст реплики', chosen: 'Предпочтительный ответ', rejected: 'Отвергнутый ответ',
}
const filters = {
  clean: 'Убрать технический мусор', html: 'Очистить разметку HTML', dedup: 'Исключить точные дубликаты',
  near_dedup: 'Проверить похожие записи', quality: 'Отсеять повреждённый текст', remove_repeated_lines: 'Убрать повторяющиеся строки',
}
const privacy = { flag: 'Отметить совпадения', mask: 'Скрыть в тексте', drop: 'Отсеять документ', off: 'Не проверять' }
const kind: Record<string, string> = { text: 'Текст', chat: 'Диалог', preference: 'Предпочтения' }

function Sample({ result }: { result: Dict }) {
  const [selected, setSelected] = useState(0)
  const doc = result.items[selected] || result.items[0]
  const stats = result.stats
  return <div className="stack">
    <div className="summary-values">
      <span>Файлов <b>{num(result.files)}</b></span>
      <span>Объём <b>{bytes(result.bytes)}</b></span>
      <span>Принято <b>{num(stats.accepted)} из {num(stats.seen)}</b></span>
    </div>
    {(result.warnings || []).map((message: string) => <Notice key={message} tone="warn">{message}</Notice>)}
    {result.columns.length > 0 && <small>Поля источника · {result.columns.join(', ')}</small>}
    {doc ? <>
      <div className="split">
        <select className="short-select" aria-label="Документ из выборки" value={selected} onChange={e => setSelected(+e.target.value)}>
          {result.items.map((item: Dict, i: number) => <option key={i} value={i}>Пример {i+1} · {kind[item.kind]}</option>)}
        </select>
        <small>{num(doc.chars)} символов · {num(doc.words)} слов</small>
      </div>
      {doc.flags.length > 0 && <Notice tone="warn">Сработал фильтр персональных данных или повреждённого текста. Проверьте результат.</Notice>}
      <div className="sample-columns">
        <div><h3>До обработки</h3><div className="sample-text">{doc.original}</div></div>
        <div><h3>После обработки</h3><div className="sample-text">{doc.text}</div></div>
      </div>
      <small>{doc.source} · запись {doc.position}</small>
    </> : <Notice tone="warn">Выборка пуста. Проверьте фильтры и сопоставление полей.</Notice>}
    <Readings rows={[
      ['Дубликаты', num(stats.duplicates)], ['Похожие записи', num(stats.near_duplicates)],
      ['Отфильтровано', num(stats.filtered)], ['Отмечено для проверки', num(stats.flagged)],
    ]}/>
    <small>Показаны первые {num(stats.seen)} записей до разбиения. Статистика относится только к выборке.</small>
    {result.formats && <small>Форматы · {Array.isArray(result.formats) ? result.formats.join(', ') :
      Object.entries(result.formats).map(([format,count]) => format + ' × ' + num(Number(count))).join(', ')}</small>}
    {result.suggestions?.map((message:string) => <Notice key={message}>{message}</Notice>)}
  </div>
}

export default function Prepare() {
  const { state, target, go, submit, toast } = useStudio()
  const download = state.items.find(item => item.id === target && item.kind === 'download')
  const [input, setInput] = useState<string>(() => (download?.meta.files || []).map((file: Dict) => download?.path + '\\' + file.path).join('\n'))
  const [name, setName] = useState(download?.name || '')
  const [opts, setOpts] = useState(defaults)
  const [preview, setPreview] = useState<{ result: Dict, key: string }>()
  const [schedule, setSchedule] = useState<Schedule>({})
  const [job, setJob] = useState('')
  const [drag, setDrag] = useState(false)
  const [pipeline, setPipeline] = useState(false)
  const { run, busy, error } = useAction()
  const paths = [...new Set(input.split(/\r?\n/).map(v => v.trim().replace(/^"(.*)"$/, '$1')).filter(Boolean))]
  const autoName = paths[0]?.split(/[\\/]/).filter(Boolean).at(-1)?.replace(/\.[^.]+$/, '') || ''
  const params = { paths, options: opts }
  const key = JSON.stringify(params)
  const fresh = preview?.key === key
  const change = (field: string, value: unknown) => setOpts(options => ({ ...options, [field]: value }))
  const training = 100 - opts.val_pct - opts.test_pct
  const jobInfo = state.jobs.find(j => j.id === job)
  const pending = jobInfo && ['running', 'queued'].includes(jobInfo.status)
  function addFiles(added: string[]) {
    if (added.length) setInput([...new Set([...paths, ...added])].join('\n'))
  }
  function choose(type: 'files' | 'folder') {
    run(async () => addFiles(await window.forge!.pick(type)))
  }
  function previewData() {
    run(async () => {
      const result = await api('preview', params)
      setPreview({ result, key })
      window.dispatchEvent(new CustomEvent('forge-learn',{detail:'text-previewed'}))
      if (window.innerWidth < 1080) document.getElementById('sample')?.scrollIntoView({ block: 'start' })
    })
  }
  function prepare() {
    run(async () => {
      const task = await submit('prepare', name || autoName, params, schedule)
      setJob(task.id)
      toast('Подготовка добавлена в очередь', 'info')
    })
  }
  if(target==='guided')return <GuidedSetup Sample={Sample}/>
  return <Page title="Обработка данных" actions={<>
    <Button onClick={()=>go('prepare','guided')}>Пошаговое обучение</Button>
    <Button icon={DatabaseIcon} onClick={() => go('datasets')}>Библиотека</Button>
  </>}>
    <form className="columns prepare" onSubmit={e => { e.preventDefault(); previewData() }}>
      <section className="stack">
        <Panel title="Исходные материалы" className="source-files">
          <div className="stack">
            <div className={'dropzone' + (drag ? ' dropping' : '')}
              onDragOver={e => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
              onDrop={e => {
                e.preventDefault(); setDrag(false)
                const added = [...e.dataTransfer.files].map(file => window.forge?.path(file) || '').filter(Boolean)
                if (added.length) addFiles(added)
                else toast('В браузере вставьте полный путь к файлу или папке вручную.', 'info')
              }}>
              <FolderPlus/>
              <div><strong>{window.forge ? 'Перетащите сюда файлы или папку' : 'Укажите пути на этом компьютере'}</strong>
                <small>Исходники останутся без изменений</small></div>
              <div className="row">{window.forge && <>
                <Button busy={busy} icon={Files} onClick={() => choose('files')}>Файлы</Button>
                <Button busy={busy} icon={FolderOpen} onClick={() => choose('folder')}>Папка</Button>
              </>}<Button data-learn="text-demo" busy={busy} onClick={()=>run(async()=>{
                const demo=await api('demo_info',{language:document.documentElement.lang})
                addFiles([demo.path])
                if(!name && !paths.length) setName(demo.name)
                window.dispatchEvent(new CustomEvent('forge-learn',{detail:'text-added'}))
              })}>Учебный пример</Button>
              <Button variant="ghost" icon={Search} onClick={() => go('search')}>Поиск данных</Button></div>
            </div>
            <Field label="Пути к файлам и папкам" hint="Каждый путь с новой строки. Для папок будут найдены поддерживаемые документы.">
              <textarea className="mono" rows={3} placeholder="Полный путь к файлу или папке" required value={input} onChange={e => setInput(e.target.value)}/>
            </Field>
            <Field label="Название датасета"><input placeholder={autoName || 'Введите название'} value={name} onChange={e => setName(e.target.value)}/></Field>
          </div>
        </Panel>
        <Panel title="Извлечение и очистка" actions={<Button className="slim" variant="ghost" onClick={() => setOpts(defaults)}>Сбросить</Button>}>
          <div className="stack">
            <div className="grid2">
              <Field label="Кодировка"><select value={opts.encoding} onChange={e => change('encoding', e.target.value)}>
                <option value="auto">Определить автоматически</option>{['utf-8','utf-8-sig','utf-16','windows-1251','cp866','koi8-r','latin-1','cp1252'].map(v => <option key={v} value={v}>{v.toUpperCase()}</option>)}
              </select></Field>
              <Field label="Деление текста"><select value={opts.split} onChange={e => change('split', e.target.value)}>
                <option value="document">Целые документы</option><option value="line">Строки</option><option value="paragraph">Абзацы</option>
              </select></Field>
              <Field label="Язык"><select value={opts.language} onChange={e => change('language', e.target.value)}>
                <option value="all">Все языки</option><option value="ru">Русский</option><option value="en">Английский</option>
              </select></Field>
              <Field label="Нормализация Unicode"><select value={opts.normalize} onChange={e => change('normalize', e.target.value)}>
                <option value="none">Выключена</option><option>NFC</option><option>NFKC</option>
              </select></Field>
              <NumberField label="Минимум символов" min={0} max={2000000} value={opts.min_chars} onChange={n => change('min_chars', n)}/>
              <Field label="Персональные данные и секреты"><select value={opts.privacy} onChange={e => change('privacy', e.target.value)}>
                {Object.entries(privacy).map(([key, value]) => <option key={key} value={key}>{value}</option>)}
              </select></Field>
            </div>
            <div className="grid2">{Object.entries(filters).map(([field, label]) =>
              <Toggle key={field} checked={opts[field]} onChange={checked => change(field, checked)}>{label}</Toggle>)}
            </div>
            <details className="fold"><summary>Сопоставление столбцов JSON, CSV и Parquet</summary>
              <div className="stack">
                <small>По умолчанию поля определяются автоматически. Введите имена столбцов или выберите их после предпросмотра.</small>
                <datalist id="columns">{preview?.result.columns.map((value: string) => <option key={value}>{value}</option>)}</datalist>
                <div className="grid2">{Object.entries(mapping).map(([field, label]) =>
                  <Field key={field} label={label}><input list="columns" placeholder="Автоматически" value={opts.mapping[field] || ''} onChange={e => {
                    const next = { ...opts.mapping }
                    if (e.target.value) next[field] = e.target.value
                    else delete next[field]
                    change('mapping', next)
                  }}/></Field>)}</div>
              </div>
            </details>
          </div>
        </Panel>
        <Panel title="Разбиение корпуса">
          <div className="stack">
            <div className="grid3">
              <NumberField label="Проверка, %" min={0} max={99} step="any" value={opts.val_pct} onChange={n => change('val_pct', n)}/>
              <NumberField label="Тест, %" min={0} max={99} step="any" value={opts.test_pct} onChange={n => change('test_pct', n)}/>
              <NumberField label="Начальное число" min={0} value={opts.seed} onChange={n => change('seed', n)}/>
            </div>
            {training > 0 ? <><div className="split-line"><i style={{ flex: training }}/><i style={{ flex: opts.val_pct }}/><i style={{ flex: opts.test_pct }}/></div>
              <small>Цель для обучения · {num(training, 2)} %. Части исходного документа остаются в одной выборке. На малом наборе доли могут отличаться.</small></> :
              <Notice tone="error">Оставьте часть данных для обучения.</Notice>}
            <details className="fold"><summary>Порядок и время запуска</summary><ScheduleFields value={schedule} set={setSchedule}/></details>
          </div>
        </Panel>
      </section>
      <div className="stack sticky" id="sample">
        <Panel title="Предпросмотр" className="preview">
          <div className="stack">
            <div className="preview-tools"><NumberField label="Примеров" min={1} max={100} value={opts.sample} onChange={n => change('sample', n)}/>
              <Button type="submit" data-learn="text-preview" icon={ScanText} busy={busy} disabled={!paths.length || !(training > 0)}>{preview ? 'Обновить' : 'Проверить'}</Button>
            </div>
            {error && <Notice tone="error">{error}</Notice>}
            {preview && !fresh && <Notice tone="warn">Настройки изменены. Обновите проверку.</Notice>}
            {fresh ? <Sample result={preview.result}/> : <Empty title="Сравните тексты" icon={ListFilter}>Проверьте извлечение и фильтры до создания новой версии.</Empty>}
            <Button variant="primary" disabled={!fresh || !paths.length || !(training > 0) || !(name || autoName).trim() || pending}
              busy={busy} data-learn="text-create" onClick={prepare}>Подготовить датасет<ArrowRight/></Button>
            {fresh && <Button disabled={busy || !!pending} onClick={() => setPipeline(true)}>Настроить цепочку обучения</Button>}
            <JobProgress id={job} action={item => <><Button onClick={() => go('datasets', item.id)}>Открыть данные</Button>
              <Button onClick={() => go('tokenizers', item.id)}>Создать токенизатор</Button></>}/>
          </div>
        </Panel>
      </div>
    </form>
    {pipeline && <PipelineDialog origin={{paths,prep:opts,name:name || autoName,schedule}} close={() => setPipeline(false)}/>}
  </Page>
}
