import { useState } from 'react'
import { ArrowRight, Download, FilePlus2, Network, Upload } from 'lucide-react'
import { byKind, num, useAction, useStudio } from '../studio'
import { Button, Empty, Field, ItemField, JobProgress, NumberField, Notice, Page, Panel, PathInput, TabBar } from '../ui'
import TokenView from '../TokenView'
import { ScheduleFields } from '../runs'

const algorithms = {
  byte_bpe: 'BPE на байтах', bpe: 'BPE', unigram: 'Unigram', wordpiece: 'WordPiece', sentencepiece: 'SentencePiece BPE',
}
const examples = {
  'Русский': 'Сегодня утром я открыл окно. Во дворе пахло мокрым асфальтом.',
  'Английский': 'This morning I opened the window. The yard smelled of wet pavement.',
  'Код': 'def square(n):\n    return n ** 2\n\nprint(square(7))',
}

export default function Tokenizers() {
  const { state, target, go, submit } = useStudio()
  const items = byKind(state.items, 'tokenizer')
  const datasets = byKind(state.items, 'dataset').filter(i => !i.meta.review_required && i.meta.train > 0)
  const [mode, setMode] = useState<'train'|'import'>('train')
  const [dataset, setDataset] = useState(datasets.find(item => item.id === target)?.id || datasets[0]?.id || '')
  const [name, setName] = useState('')
  const [path, setPath] = useState('')
  const [algorithm, setAlgorithm] = useState<keyof typeof algorithms>('byte_bpe')
  const [vocab, setVocab] = useState(4096)
  const [normalize, setNormalize] = useState('none')
  const [frequency, setFrequency] = useState(2)
  const [chars, setChars] = useState(20_000_000)
  const [extra, setExtra] = useState('')
  const [selected, setSelected] = useState(items.find(i => i.id === target)?.id || items[0]?.id || '')
  const [second, setSecond] = useState('')
  const [text, setText] = useState(examples['Русский'])
  const [task, setTask] = useState('')
  const [schedule, setSchedule] = useState({})
  const { busy, run, error } = useAction()
  const job = state.jobs.find(j => j.id === task)
  const justCreated = job?.kind !== 'export_tokenizer' ? job?.result.item_id : ''
  const tokenizer = items.find(item => item.id === (selected || justCreated)) || items[0]
  const datasetName = datasets.find(d => d.id === dataset)?.name
  const auto = mode === 'train' ? algorithms[algorithm] + (datasetName ? ' · ' + datasetName : '') : path.split(/[\\/]/).at(-1)
  const special = extra.split('\n').map(s => s.trim()).filter(Boolean)
  const start = () => run(async () => {
    const job = mode === 'import'
      ? await submit('import_tokenizer', (name || auto || '').trim(), { path: path.trim() })
      : await submit('train_tokenizer', name || auto || '', { dataset, options: {
        algorithm, vocab_size: vocab, min_frequency: frequency, normalize, special_tokens: special, sample_chars: chars,
      } }, schedule)
    setTask(job.id)
    setSelected('')
    setSecond('')
  })
  const disabled = mode === 'train' ? !dataset : !path.trim()
  return <Page title="Токенизаторы" actions={tokenizer && <Button variant="primary" icon={Network} onClick={() => go('create', tokenizer.id)}>Создать модель</Button>}>
    <div className="token-workspace">
      <form className="stack" onSubmit={e => { e.preventDefault(); start() }}>
        <Panel className="stack">
          <TabBar value={mode} onChange={setMode} label="Источник словаря" tabs={[['train','Обучить'],['import','Импортировать']]}/>
          {mode === 'train' && !datasets.length ? <Empty title="Подготовьте обучающие примеры" actions={<Button icon={FilePlus2} onClick={() => go('prepare')}>Добавить данные</Button>}>
            Для словаря используются только документы обучающей выборки.
          </Empty> : <>
            <Field label="Название токенизатора"><input placeholder={auto || 'Название словаря'} value={name} onChange={e => setName(e.target.value)}/></Field>
            {mode === 'train' ? <>
              <ItemField label="Датасет" kind="dataset" value={dataset} onChange={setDataset}
                filter={item => !item.meta.review_required && item.meta.train > 0} hint="Только обучающая выборка"/>
              <Field label="Алгоритм"><select value={algorithm} onChange={e => setAlgorithm(e.target.value as keyof typeof algorithms)}>
                {Object.entries(algorithms).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
              </select></Field>
              <Field label="Целевой размер словаря" hint="Итоговый словарь зависит от объёма текста.">
                <input type="number" list="vocab-sizes" min={6 + special.length + (['byte_bpe','sentencepiece'].includes(algorithm) ? 256 : 8)}
                  max={262144} value={Number.isFinite(vocab) ? vocab : ''} required onChange={e => setVocab(e.target.valueAsNumber)}/>
              </Field>
              <datalist id="vocab-sizes">{[4096,8192,16384,32768,65536].map(n => <option key={n} value={n}/>)}</datalist>
              <small>Каждые 1 024 новых токена добавляют 1 024 × ширина модели параметров на матрицу словаря.</small>
              <details className="fold"><summary>Тонкая настройка</summary><div className="stack">
                <Field label="Нормализация Unicode"><select value={normalize} onChange={e => setNormalize(e.target.value)}>
                  <option value="none">Выключена</option><option>NFC</option><option>NFKC</option>
                </select></Field>
                {!['unigram', 'sentencepiece'].includes(algorithm) && <NumberField label="Минимальная частота" value={frequency} min={1} onChange={setFrequency}/>}
                <NumberField label="Символов в выборке" value={chars} min={1} max={100000000} onChange={setChars}/>
                <Field label="Дополнительные служебные токены" hint="По одному на строку. Базовые маркеры ответов, начала и конца фиксированы.">
                  <textarea rows={3} value={extra} onChange={e => setExtra(e.target.value)}/>
                </Field>
                <ScheduleFields value={schedule} set={setSchedule}/>
              </div></details>
            </> : <PathInput label="Файл токенизатора" placeholder="tokenizer.json или ru.model" value={path} onChange={setPath}/>}
            <Button variant="primary" type="submit" icon={mode === 'train' ? ArrowRight : Upload} disabled={Boolean(disabled) || job?.status === 'running' || job?.status === 'queued'} busy={busy}>
              {mode === 'train' ? 'Обучить токенизатор' : 'Импортировать токенизатор'}
            </Button>
          </>}
          {error && <Notice tone="error">{error}</Notice>}
          <JobProgress id={task} action={item => item.kind === 'tokenizer' ?
            <Button onClick={() => go('create', item.id)}>Создать модель<ArrowRight/></Button> :
            <Button onClick={() => go('storage', item.id)}>Открыть экспорт</Button>}/>
        </Panel>
      </form>
      <Panel title="Разбиение текста" actions={tokenizer && <Button variant="ghost" icon={Download} busy={busy} onClick={() => run(async () => {
        const job = await submit('export_tokenizer', tokenizer.name + ' · экспорт', { tokenizer: tokenizer.id })
        setTask(job.id)
      })}>Экспорт</Button>}>
        {tokenizer ? <div className="stack">
          <div className="grid2">
            <ItemField kind="tokenizer" label="Словарь" value={tokenizer.id} onChange={id => { setSelected(id); if (id === second) setSecond('') }}/>
            <ItemField kind="tokenizer" label="Сравнить с" optional="Без сравнения" value={second} filter={item => item.id !== tokenizer.id} onChange={setSecond}/>
          </div>
          <small>{algorithms[tokenizer.meta.algorithm as keyof typeof algorithms] || tokenizer.meta.algorithm || tokenizer.meta.kind} · {num(tokenizer.meta.vocab_size)} токенов · SHA-256 {tokenizer.meta.fingerprint?.slice(0, 14)}…</small>
          <Field label="Текст для проверки"><textarea rows={4} value={text} maxLength={65536} onChange={e => setText(e.target.value)}/></Field>
          <div className="row">{Object.entries(examples).map(([name, content]) => <Button className="slim" key={name} onClick={() => setText(content)}>{name}</Button>)}</div>
          <TokenView tokenizer={tokenizer.id} text={text} name={second ? tokenizer.name : undefined}/>
          {second && <><hr/><TokenView tokenizer={second} text={text} name={items.find(item => item.id === second)?.name}/></>}
        </div> : <Empty title="Проверьте свой словарь">После создания токенизатора здесь появятся части текста, их идентификаторы и результат обратной сборки.</Empty>}
      </Panel>
    </div>
  </Page>
}
