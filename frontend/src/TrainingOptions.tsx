import { useState } from 'react'
import { useStudio, type Dict } from './studio'
import { Button, Field, Notice, NumberField, Panel, Toggle } from './ui'
import { DeviceField, NumericOptions } from './modelTools'

const questions = ['Привет! Как тебя зовут?', 'Расскажи о себе.', 'Почему идёт дождь?', 'Сколько будет два плюс два?',
  'Объясни, что такое искусственный интеллект.', 'Напиши небольшую историю про космос.', 'Продолжи предложение. Однажды утром я проснулся и…']

export function ArchitectureOptions({ values, change }: { values: Dict, change: (key: string, value: unknown) => void }) {
  const c = values
  return <div className="stack">
    <NumericOptions values={c} onChange={change} cols={3} fields={[
      ['layers','Блоки',1,256,'Глубина декодера'], ['width','Ширина',4,32768,'Признаки токена'],
      ['ffn','Размер FFN',1,131072,'Промежуточный слой'],
      ['heads','Головы',1,256,'Запросы внимания'], ['kv_heads','Головы KV',1,c.heads,'Ключи и значения'],
      ['context','Контекст',2,131072,'Токенов в окне'],
    ]}/>
    <div className="grid3">
      <Field label="Активация"><select value={c.activation} onChange={e => change('activation', e.target.value)}>
        <option value="swiglu">SwiGLU</option><option value="gelu">GELU</option><option value="geglu">GeGLU</option>
      </select></Field>
      <Field label="Нормализация"><select value={c.norm} onChange={e => change('norm', e.target.value)}>
        <option value="rmsnorm">RMSNorm</option><option value="layernorm">LayerNorm</option>
      </select></Field>
      <Field label="Позиции"><select value={c.position} onChange={e => change('position', e.target.value)}>
        <option value="rope">RoPE</option><option value="learned">Обучаемые</option>
      </select></Field>
    </div>
    <NumericOptions values={c} onChange={change} cols={3} fields={[
      ['dropout', 'Доля отключений', 0, .95, 'Случайное выключение активаций','any'],
      ['init_std', 'Разброс весов', .0000001, 1, 'Масштаб начальной инициализации','any'],
      ['window', 'Окно внимания', 0, c.context, '0 для всего доступного контекста'],
    ]}/>
    {c.position === 'rope' && <NumberField label="Основание RoPE" value={c.rope_theta} onChange={n => change('rope_theta', n)}
      hint="Масштаб частот позиционного вращения" min={1} max={1e10} step="any"/>}
    <div className="grid2">
      <Toggle checked={c.tie_weights} onChange={v => change('tie_weights', v)}>Общие веса входа и выхода</Toggle>
      <Toggle checked={c.bias} onChange={v => change('bias', v)}>Смещения в проекциях</Toggle>
    </div>
  </div>
}

export function TrainingOptions({ train, set, config, tuning, expert }: {
  train: Dict, set: (next: Dict) => void, config: Dict, tuning: boolean, expert: boolean
}) {
  const { state } = useStudio()
  const change = (key: string, value: unknown) => set({ ...train, [key]: value })
  const [layers, setLayers] = useState((train.train_layers || []).join(', '))
  const [prompts, setPrompts] = useState<string>((train.prompts || []).join('\n'))
  const adapter = train.mode.startsWith('lora')
  return <>
    <Panel title={tuning ? 'Метод дообучения' : 'Параметры обучения'}>
      <div className="stack">
        <div className="grid2">
          <DeviceField value={train.device} onChange={device => set({ ...train, device, precision: device === 'cpu' ? 'fp32' : 'bf16' })}/>
          <Field label="Режим" hint={train.mode.includes('sft') ? 'Ошибка считается только на репликах ассистента.' : 'Обучение на продолжении всех текстов.'}>
            <select value={train.mode} onChange={e => set({ ...train, mode: e.target.value,
              whole_examples: e.target.value.includes('sft') && Boolean(train.whole_examples),
              qlora: e.target.value.startsWith('lora') && Boolean(train.qlora) })}>
              <option value="pretrain">{tuning ? 'Полное · все токены' : 'Предобучение'}</option>
              <option value="sft">Обучение на ответах · SFT</option>
              {tuning && <><option value="lora">LoRA · все токены</option><option value="lora_sft">LoRA · ответы</option></>}
            </select>
          </Field>
        </div>
        {train.mode.includes('sft') && <Toggle checked={Boolean(train.whole_examples)} onChange={v => change('whole_examples', v)}
          hint="Один диалог на окно. Слишком длинные примеры пропускаются.">Обучать только на целых диалогах</Toggle>}
        {adapter && <div className="stack">
          <div className="stack tight">
            <Toggle checked={Boolean(train.qlora)} onChange={v => change('qlora',v)}
              hint="Хранить замороженные линейные слои в памяти по 4 бита на вес.">Квантизованная основа NF4</Toggle>
            {train.qlora && <small>Понадобятся исходные веса Forge. При вычислениях временно восстанавливается одна матрица.
              Точка хранит округлённые значения в FP32 и не экономит место на диске. Режим экспериментальный, без двойного квантования и страничного оптимизатора.</small>}
          </div>
          <NumericOptions values={train} cols={3} onChange={change} fields={[
            ['rank', 'Ранг LoRA', 1, 1024, 'Размер внутренней проекции'],
            ['alpha', 'Альфа', .000001, 65536, 'Масштаб адаптера', 'any'],
            ['lora_dropout', 'Доля отключений', 0, .95, 'Регуляризация адаптера', 'any'],
          ]}/>
          <div className="stack tight"><strong>Проекции для адаптера</strong><div className="row">
            {['q','k','v','out','up','gate','down'].filter(name => config.activation !== 'gelu' || name !== 'gate').map(name => <Toggle key={name}
              checked={train.targets.includes(name)}
              onChange={v => change('targets', v ? [...train.targets, name] : train.targets.filter((t: string) => name !== t))}>
              {name}
            </Toggle>)}
          </div><small>Исходные параметры замораживаются. Обучаются только матрицы LoRA указанных проекций.</small></div>
        </div>}
        <NumericOptions values={train} cols={3} onChange={change} fields={[
          ['steps', 'Число шагов', 1, 1e9, 'Обновления весов'],
          ['batch_size', 'Размер батча', 1, 65536, 'Столько примеров модель обрабатывает вместе. Большой батч требует больше памяти. Если она заканчивается, уменьшите батч и увеличьте накопление.'],
          ['lr', 'Темп обучения', 1e-12, 1, 'Размер шага оптимизатора', 'any'],
        ]}/>
        {(expert || tuning) && <>
          <hr/>
          <h3>Оптимизация весов</h3>
          <div className="grid2">
            <Field label="Точность"><select value={train.precision} disabled={train.device === 'cpu'} onChange={e => change('precision', e.target.value)}>
              <option value="fp32">FP32</option><option value="bf16">BF16 · AMP</option><option value="fp16">FP16 · AMP</option>
            </select></Field>
            <Field label="Оптимизатор"><select value={train.optimizer} onChange={e => change('optimizer', e.target.value)}>
              <option value="adamw">AdamW</option><option value="sgd">SGD</option>
            </select></Field>
            <Field label="Расписание темпа"><select value={train.schedule} onChange={e => change('schedule', e.target.value)}>
              <option value="cosine">Косинусное</option><option value="linear">Линейное</option><option value="constant">Постоянное</option>
            </select></Field>
            <NumberField label="Разогрев, шагов" min={0} max={train.steps} value={train.warmup_steps} onChange={v => change('warmup_steps', v)}/>
          </div>
          <h3>Пакеты и устойчивость вычислений</h3>
          <NumericOptions values={train} cols={2} onChange={change} fields={[
            ['accumulation', 'Накопление градиента', 1, 65536, 'Число батчей перед одним обновлением весов. Помогает обучаться на меньшем объёме памяти.'],
            ['sequence_length','Длина окна',0, config.context,'0 использует контекст модели'],
            ['weight_decay','Регуляризация весов',0,1,'Коэффициент затухания','any'],
            ['clip','Предел нормы',1e-9,1e5,'Сдерживает скачки градиента','any'],
            ['threads','Потоки CPU',1,Math.min(256,state.hardware.cpu.threads || 256)],
            ['seed','Начальное число',0,Number.MAX_SAFE_INTEGER],
          ]}/>
          {tuning && <Field label="Обучаемые блоки" hint="Номера от 1 через запятую. Оставьте пустым, чтобы обучать все доступные параметры.">
            <input value={layers} placeholder="Все" onChange={e => {
              setLayers(e.target.value)
              change('train_layers', e.target.value.split(/[\s,]+/).filter(Boolean).map(Number))
            }}/>
          </Field>}
          <Toggle checked={train.gradient_checkpointing} onChange={v => change('gradient_checkpointing', v)}>Пересчитывать активации при обратном проходе для экономии памяти</Toggle>
          <Toggle checked={train.prefetch} onChange={v => change('prefetch', v)}>Готовить следующий пакет заранее</Toggle>
        </>}
        <details className="fold"><summary>Проверка и контрольные точки</summary>
          <NumericOptions values={train} onChange={change} fields={[
            ['eval_interval','Проверка, каждые N шагов',0,1e9,'0 отключает проверку'],
            ['eval_batches','Пакетов для проверки',1,4096],
            ['save_interval','Сохранять каждые N шагов',0,1e9,'0 отключает интервал'],
            ['save_seconds','Сохранять каждые N секунд',0,315360000,'0 отключает таймер'],
            ['keep','Хранить версий',1,10000,'Старые автосохранения удаляются при ротации. Ручные точки, последняя и лучшая версии защищены.'],
            ['log_interval','Журнал, каждые N шагов',1,1e9],
          ]}/>
        </details>
        <details className="fold"><summary>Контрольные запросы для эволюции</summary>
          <div className="stack">
            {!prompts.trim() && <Button onClick={() => { setPrompts(questions.join('\n')); change('prompts',questions) }}>Заполнить семь вопросов</Button>}
            <Field label="По одному запросу на строку" hint="До 16 вопросов. Частая генерация замедляет обучение.">
              <textarea rows={4} value={prompts} placeholder="Почему идёт дождь?" onChange={e => {
                setPrompts(e.target.value)
                change('prompts', e.target.value.split('\n').map(line => line.trim()).filter(Boolean))
              }}/>
            </Field>
            <NumericOptions values={train} onChange={change} fields={[
              ['sample_interval','Генерация каждые N шагов',0,1e9], ['sample_tokens','Токенов на ответ',1,512],
            ]}/>
            {!!train.prompts?.length && <small>{train.sample_interval ?
              'Ответы сохранятся до обучения, на контрольных шагах и при завершении. Архив ответов сохранится даже после ротации весов.' :
              'Интервал равен нулю. Контрольные ответы отключены.'}</small>}
            {train.prompts?.length > 0 && train.sample_interval > 0 && train.sample_interval < 10 &&
              <Notice tone="warn">Частые контрольные точки и генерация могут заметно замедлить обучение.</Notice>}
          </div>
        </details>
      </div>
    </Panel>
  </>
}

const limitRows: [string,string,number,number][] = [
  ['gpu_temp','Температура GPU, °C',30,110], ['hysteresis','Гистерезис, °C',0,30],
  ['vram_gb','Видеопамять, ГиБ',.1,10000], ['ram_gb','Оперативная память, ГиБ',.1,100000],
  ['disk_gb','Свободно на диске, ГиБ',.1,100000], ['energy_kwh','Энергия GPU, кВт·ч',.000001,100000],
]
export function StopOptions({ train, set, limits, setLimits }: {
  train: Dict, set: (next: Dict) => void, limits: Dict, setLimits: (next: Dict) => void
}) {
  const { state } = useStudio()
  return <div className="stack" data-learn="stop-options">
    <small>Обучение закончится по первому выполненному условию. Ноль отключает дополнительное ограничение.</small>
    <NumericOptions values={train} onChange={(key,v) => {
      set({ ...train, [key]: v })
      if (key==='patience' && Number(v)>0) window.dispatchEvent(new CustomEvent('forge-learn',{detail:'patience-set'}))
    }} fields={[
      ['max_seconds', 'Секунд', 0, 315360000], ['max_tokens','Токенов',0,Number.MAX_SAFE_INTEGER],
      ['max_epochs','Эпох',0,1e9,'Допускается часть эпохи','any'], ['target_loss','Целевая ошибка',0,1e6,'На проверочных данных','any'],
      ['patience','Проверок без улучшения',0,1e9],
    ]}/>
    <hr/>
    <h3>Защита ресурсов</h3>
    <small>Пустое поле применяет общую настройку. Пороги управляют только задачей, частоты и мощность оборудования не меняются.</small>
    <div className="grid2">
      {limitRows.filter(([k]) => train.device !== 'cpu' || k === 'ram_gb' || k === 'disk_gb').map(([key,label,min,max]) =>
        <Field key={key} label={label}>
          <input type="number" min={min} max={max} step="any" value={limits[key] ?? ''}
            placeholder={String(state.settings[key] ?? 'По умолчанию')} onChange={e => {
              const next = { ...limits }
              if (e.target.value === '') delete next[key]
              else next[key] = e.target.valueAsNumber
              setLimits(next)
            }}/>
        </Field>)}
    </div>
    {train.device !== 'cpu' && <Notice>Проверка свободной памяти до запуска не исключает исчерпание VRAM во время обучения.</Notice>}
  </div>
}
