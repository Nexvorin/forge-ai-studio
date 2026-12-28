import { useState } from 'react'
import { Plus, Save, X } from 'lucide-react'
import { api, byKind, num, useAction, useStudio, type Dict, type Item, type Job } from './studio'
import { eligible } from './modelTools'
import { Button, Field, Modal, Notice } from './ui'

export type SourceWeight = { id: string, weight: number }
export function trainingPacks(jobs: Job[], tokenizer?: Item) {
  const packs = new Map<string, Dict>()
  for (const job of jobs) {
    if (job.params.tokenizer !== tokenizer?.id) continue
    for (const pack of job.result?.packs || []) {
      if (pack.tokenizer_hash && pack.tokenizer_hash === tokenizer?.meta.fingerprint && !packs.has(pack.id)) packs.set(pack.id, pack)
    }
  }
  return packs
}
export function Mixture({ sources, set, seed, setSeed, tokenizer, totalTokens }: {
  sources: SourceWeight[], set: (sources: SourceWeight[]) => void, seed: number, setSeed: (value: number) => void,
  tokenizer?: Item, totalTokens?: number
}) {
  const { state, refresh, go, toast } = useStudio()
  const [editing, setEditing] = useState(false)
  const [recipe, setRecipe] = useState('')
  const { run, busy, error } = useAction()
  const datasets = state.items.filter(eligible)
  const choices = byKind(state.items, 'recipe')
  const sum = sources.reduce((total, source) => total + source.weight, 0)
  const unused = datasets.filter(item => !sources.some(s => s.id === item.id))
  const [next, setNext] = useState('')
  const selected = unused.find(item => item.id === next) || unused[0]
  const packs = trainingPacks(state.jobs, tokenizer)
  if (!datasets.length) return <Notice>Нет доступных обучающих наборов. <button type="button" className="text-link" onClick={() => go('prepare')}>Добавить данные</button></Notice>
  return <div className="stack">
    <div className="split"><h3>Состав корпуса</h3>
      <Button variant="ghost" className="slim" icon={Save} disabled={!sources.length || sum <= 0} onClick={() => setEditing(true)}>Сохранить смесь</Button>
    </div>
    {choices.length > 0 && <select aria-label="Применить смесь" value="" onChange={e => {
      const recipe = choices.find(item => item.id === e.target.value)
      if (recipe) { set(recipe.meta.sources); setSeed(recipe.meta.seed) }
    }}>
      <option value="">Загрузить сохранённую смесь</option>
      {choices.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
    </select>}
    {sources.map((source, i) => {
      const item = datasets.find(d => d.id === source.id)
      const probability = sum > 0 ? source.weight / sum : 0
      const pack = packs.get(source.id)
      const repeats = pack?.train && totalTokens ? totalTokens * probability / pack.train : null
      return <div className="mixture-source" key={source.id}>
        <div className="row">
          <select aria-label={'Источник ' + (i + 1)} value={source.id} className="grow" onChange={e => set(sources.map((s, j) => i === j ? { ...s, id: e.target.value } : s))}>
            {!item && <option value={source.id}>Датасет недоступен</option>}
            {datasets.filter(d => !sources.some(s => s.id === d.id) || d.id === source.id).map(d => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
          <Button variant="ghost" icon={X} title="Исключить из смеси" onClick={() => set(sources.filter((_, j) => i !== j))}/>
        </div>
        {sources.length > 1 && <div className="source-rate">
          <input type="range" aria-label={'Вес ' + (item?.name || '')} min={0} max={100} value={source.weight}
            onChange={e => set(sources.map((s, j) => i === j ? { ...s, weight: +e.target.value } : s))}/>
          <span className="mono">{num(100 * probability, 1)} %</span>
        </div>}
        {item && <small>Документы · обучение {num(item.meta.train)}, проверка {num(item.meta.val)}, тест {num(item.meta.test)}</small>}
        {pack && <small>Токены в корпусе · {num(pack.train)}{repeats != null && ' · около ' + num(repeats, 2) + ' прохода'}</small>}
        {pack?.train_unique != null && <small>Разные ID токенов · обучение {num(pack.train_unique)}, проверка {num(pack.val_unique)}, тест {num(pack.test_unique)}</small>}
        {repeats && repeats > 5 ? <small className="warning">Частые повторы. Следите за ростом ошибки на проверке.</small> : null}
      </div>
    })}
    {selected && <div className="row">
      <select className="grow" aria-label="Дополнительный источник" value={selected.id} onChange={e => setNext(e.target.value)}>
        {unused.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
      </select>
      <Button icon={Plus} onClick={() => set([...sources, { id: selected.id, weight: 50 }])}>Добавить</Button>
    </div>}
    {sum === 0 && <Notice tone="warn">Добавьте набор с положительным весом.</Notice>}
    {!sources.every(s => packs.has(s.id)) && <small>Точные токены и ожидаемые проходы появятся после замера скорости с этим словарём. Повторы зависят от случайной выборки.</small>}
    {sources.length > 1 && <small>Процент — вероятность выбора источника. Ползунок задаёт относительный вес. Последовательность воспроизводится по начальному числу.</small>}
    {editing && <Modal title="Сохранить состав и начальное число" onClose={() => setEditing(false)} actions={
      <Button variant="primary" busy={busy} disabled={!recipe.trim()} onClick={() => run(async () => {
        await api('recipe', { name: recipe, sources, seed })
        await refresh()
        setEditing(false)
        toast('Смесь сохранена')
      })}>Сохранить</Button>}>
      <Field label="Название смеси" hint={'Начальное число · ' + num(seed)}><input data-focus value={recipe} onChange={e => setRecipe(e.target.value)}/></Field>
      {error && <Notice tone="error">{error}</Notice>}
    </Modal>}
  </div>
}
