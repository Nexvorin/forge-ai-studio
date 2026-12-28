import { cloneElement, isValidElement, useEffect, useId, useRef, useState, type AriaAttributes, type ButtonHTMLAttributes, type ReactNode } from 'react'
import { AlertTriangle, Check, CheckCircle2, ChevronRight, CircleAlert, Copy, FolderOpen, HelpCircle, Info, LoaderCircle, X, type LucideIcon } from 'lucide-react'
import { active, api, byKind, dateTime, itemRoute, kindText, num, statusText, useAction, useStudio, type Item, type ItemKind, type Job } from './studio'

type Basic = { children?: ReactNode, className?: string }
type SectionProps = Basic & { title?: ReactNode, actions?: ReactNode }

export function Page({ title, subtitle, actions, children, className = '' }: SectionProps & { subtitle?: ReactNode }) {
  return <div className={'page ' + className}>
    <header className="page-head">
      <div><h1>{title}</h1>{subtitle && <div className="secondary">{subtitle}</div>}</div>
      {actions && <div className="row">{actions}</div>}
    </header>
    {children}
  </div>
}

export function Panel({ title, actions, children, className = '' }: SectionProps) {
  return <section className={'panel ' + className}>
    {(title || actions) && <div className="panel-head"><h2>{title}</h2>{actions && <div className="row">{actions}</div>}</div>}
    {children}
  </section>
}

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'default' | 'ghost' | 'danger', busy?: boolean, icon?: LucideIcon
}
export function Button({ variant = 'default', icon: Icon, busy, className = '', children, ...props }: ButtonProps) {
  return <button type="button" {...props} className={'btn btn-' + variant + (!children ? ' icon-btn ' : ' ') + className}
    aria-busy={busy || undefined} disabled={busy || props.disabled}
    aria-label={props['aria-label'] || (!children ? props.title : undefined)}>
    {busy ? <LoaderCircle className="spin" /> : Icon && <Icon />}
    {children}
  </button>
}

// Match both languages so existing job errors keep their help when switching UI
// language. Never use the error text to construct a command or a destination.
function recoveryAdvice(message: string) {
  if (/sha-?256|checksum|контрольн.{1,4} сумм|целостност|digest mismatch|подпис[ьи] издател/i.test(message))
    return 'Не открывайте этот файл. Сверьте источник и контрольную сумму у издателя. Загрузите проверенную копию в новую папку.'
  if (/мест[ао] на диск|disk space|no space|свободн.{1,4} мест|storage space/i.test(message))
    return 'Выберите другой диск со свободным местом для результата и временных файлов. Сохраните исходники и рабочие контрольные точки.'
  if (/памят|memory|\bv?ram\b|\boom\b/i.test(message))
    return 'Уменьшите модель, микропакет, разрешение или длину контекста. Проверьте новую оценку памяти. Для обучения можно увеличить накопление градиента.'
  if (/\bcuda\b|\bgpu\b|видеокарт|графическ.{1,4} процессор/i.test(message))
    return 'Посмотрите доступные устройства в настройках. Для короткой проверки выберите CPU, FP32 и небольшую модель.'
  if (/локальн.{1,4} сервис|local service|lost connection|потеряно соединение/i.test(message))
    return 'Дождитесь подключения и проверьте очередь. Если задача уже есть в списке, откройте её. Повторный запуск может создать копию.'
  if (/https|network|сертификат|certificate|сетев|сеть|download|подключени/i.test(message))
    return 'Проверьте адрес и доступность источника. Оставьте проверку сертификатов включённой. При наличии проверенной локальной копии используйте импорт.'
  if (/пут[ьи]|папк|каталог|path|folder|directory|запис[ьи]|permission|доступ к|access denied|already exists|уже существует/i.test(message))
    return 'Для чтения выберите доступный исходник. Для сохранения укажите новое имя в своей папке без ссылок и перенаправлений. Существующую копию оставьте на месте.'
  if (/формат|format|file|файл|структур|таблиц|columns?|\.json|датасет|dataset|выборк|примеров|samples/i.test(message))
    return 'Сверьте формат с примером в разделе данных. Попробуйте импортировать один небольшой исправный файл. Изменения вносите в копию исходных данных.'
  if (/архитектур|размерност|вес(а|ов)|энкодер|адаптер|сло[йяё]|совместим|checkpoint|architecture|weights|encoder|dimension|layers?|compatible|контрольн.{1,4} точк/i.test(message))
    return 'Сверьте тип модели, размеры слоёв и состав сохранённой версии. Для другой конфигурации создайте отдельный эксперимент. Сохраните последнюю рабочую версию.'
  return 'Проверьте выделенные поля и последнее изменение. Для эксперимента сохраните отдельную копию настроек. Перед повторным запуском проверьте очередь.'
}

export function Notice({ tone = 'info', children, className = '' }: Basic & { tone?: 'info' | 'warn' | 'error' | 'ok' }) {
  const Icon = { info: Info, warn: AlertTriangle, error: CircleAlert, ok: CheckCircle2 }[tone]
  const advice = tone === 'error' && typeof children === 'string' && recoveryAdvice(children)
  if (advice) return <div className={'notice tone-error ' + className}>
    <Icon/><div>
      <div role="alert">{children}</div>
      <details className="notice-help"><summary>Как исправить</summary>{advice}</details>
    </div>
  </div>
  return <div className={'notice tone-' + tone + ' ' + className} role={tone === 'error' ? 'alert' : 'status'}>
    <Icon/><div>{children}</div>
  </div>
}

export function Empty({ title, icon: Icon, children, actions, className = '' }: SectionProps & { icon?: LucideIcon }) {
  return <div className={'empty ' + className}>
    {Icon && <Icon size={28}/>}
    <h3>{title}</h3>
    {children && <div className="muted">{children}</div>}
    {actions && <div className="row">{actions}</div>}
  </div>
}

export function Loading({ text = 'Загружаем данные' }: { text?: string }) {
  return <div className="loading" role="status"><span>{text}</span><div/><div/></div>
}

// Repeated terms use one explanation. A page can override it for a specific operation.
const fieldHints: Record<string,string> = {
  'Микропакет':'Число примеров за один проход. При нехватке памяти уменьшите его и увеличьте накопление градиента.',
  'Шаги':'Один шаг обновляет веса. Слишком много повторов на малом наборе ведут к запоминанию примеров.',
  'Шагов на запуск':'Число обновлений весов в каждом опыте. При сравнении оставьте одинаковый бюджет.',
  'Лимит RAM, ГиБ':'Предел рабочей памяти задачи. Часть памяти нужна Windows и другим приложениям.',
  'Лимит VRAM, ГиБ':'Предел памяти на выбранной видеокарте. При его превышении уменьшите батч или разрешение.',
  'Задержать запуск при загрузке GPU от, %':'Очередь дождётся снижения нагрузки на видеокарту. Порог задаётся в процентах.',
  'Проверка, %':'Доля примеров для наблюдения за ошибкой в процессе обучения. Эти примеры не обновляют веса.',
  'Тест, %':'Отложите эту часть до выбора итоговой модели, чтобы получить независимую оценку.',
  'Минимальная частота':'Редкие сочетания не займут место в словаре. Слишком высокий порог оставит мало токенов.',
  'До фрагментов':'Больше фрагментов дают модели больше источников, но занимают место в контексте.',
  'Системная инструкция':'Общее правило для ответов в диалоге. Его текст также занимает место в контексте.',
  'Начальные веса':'Обучение начнётся с выбранной версии. Для новой архитектуры нужен совместимый комплект.',
  'Точность весов':'Число бит для хранения весов. При округлении размер файла уменьшается, а ответы могут измениться.',
  'Модель-судья':'Оценивает ответы по заданным критериям. Просмотрите решения судьи до подтверждения пар.',
  'Варианты ответа':'Варианты на одно задание. Чем их больше, тем дольше учитель готовит материал для отбора.',
  'Приоритет':'При прочих равных задача с более высоким приоритетом начнётся раньше.',
  'Предел ответа, токены':'Максимальная длина продолжения. Модель может закончить ответ раньше.',
  'Токенов на ответ':'Токен может быть частью слова. Длинные ответы требуют времени и места в контексте.',
  'Персональные данные и секреты':'Автоматический поиск может пропускать совпадения. Проверьте выборку до начала обучения.',
  'Общие веса входа и выхода':'Одна матрица служит для чтения токенов и предсказания следующего. Это уменьшает число параметров.',
  'Смещения в проекциях':'Добавляет обучаемые постоянные к выходу линейных слоёв. Настройка влияет на совместимость при экспорте.',
  'Готовить следующий пакет заранее':'Чтение данных перекрывается с вычислениями. Для следующего батча потребуется дополнительная память.',
  'Включить адаптер LoRA':'Добавляет небольшие обучаемые матрицы к выбранным слоям. Для повторного запуска сохраните основу.',
  'Встроить адаптер в отдельную копию весов':'Получится самостоятельная версия. Исходная модель и адаптер останутся в библиотеке.',
  'Экономить память пересчётом активаций':'Часть промежуточных значений вычисляется повторно. Требуется меньше памяти, но шаг может стать медленнее.',
  'Отражать по горизонтали с вероятностью 50%':'Подходит, если левая и правая сторона равнозначны. Отключите для надписей и стрелок.',
  'Ограничить энергию GPU':'Оценка строится по датчику мощности видеокарты и не учитывает весь компьютер.',
  'Скрыть названия и перемешать ответы':'Сравнивайте ответы вслепую. Порядок скрывает, какая модель написала каждый вариант.',
  'Начальное число':'Фиксирует генератор случайных чисел. Для повторения опыта оставьте прежнее значение.',
  'Потоки CPU':'Сколько потоков занимает эта задача. Меньшее число оставляет больше ресурсов другим программам.',
  'Температура GPU, °C':'Порог, при котором студия приостанавливает обучение.',
  'Гистерезис, °C':'На сколько градусов видеокарта должна остыть перед продолжением.',
  'Резерв на диске, ГиБ':'Этот объём должен остаться свободным после записи точек.',
  'Энергия GPU, кВт·ч':'Лимит энергии видеокарты на один запуск.',
  'Активация':'Функция в промежуточном слое. От неё зависят нелинейность и число параметров.',
  'Нормализация':'Выравнивает масштаб признаков внутри блока.',
  'Позиции':'Способ сообщить модели порядок токенов. RoPE поворачивает векторы внимания.',
  'Точность':'FP32 использует 32 бита. BF16 и FP16 уменьшают объём части вычислений на совместимых GPU.',
  'Оптимизатор':'Правило изменения весов. AdamW подбирает масштаб по истории градиентов.',
  'Расписание темпа':'Как меняется размер шага после разогрева.',
  'Разогрев, шагов':'Плавно увеличивает темп в начале обучения. 0 отключает разогрев.',
  'Пакетов для проверки':'Больше пакетов дают устойчивее оценку и требуют больше времени.',
  'Журнал, каждые N шагов':'Частота записи точек для графика.',
  'Генерация каждые N шагов':'Интервал записи ответов для сравнения версий. 0 отключает генерацию.',
  'Проверок без улучшения':'Остановить обучение, если проверочная ошибка перестала снижаться.',
  'Деление текста':'Определяет, что считать отдельным документом для очистки и разделения выборок.',
  'Нормализация Unicode':'Приводит разные способы записи одного символа к общей форме.',
  'Кодировка':'Если буквы искажены, укажите кодировку файла вручную.',
  'Цель обучения':'Выберите, на чём учится модель. Это могут быть ответы, вероятности токенов или пары предпочтений.',
  'Коэффициент β':'Масштаб разницы между выбранным и отклонённым ответом в DPO.',
  'Температура T':'Чем выше значение, тем равномернее распределяются вероятности учителя и ученика.',
  'Вес CE · α':'Доля ошибки по точному ответу. Остальная часть учитывает распределение учителя.',
  'Число токенов K':'Для каждого шага сохраняются K наиболее вероятных токенов учителя и суммарная вероятность остальных.',
}
export function Field({ label, hint, children, className = '' }: Basic & { label: ReactNode, hint?: ReactNode }) {
  const explanation=hint ?? (typeof label==='string' && Object.hasOwn(fieldHints,label) ? fieldHints[label] : null)
  const name=useId(), description=useId()
  const input=isValidElement<AriaAttributes>(children) && typeof children.type==='string' &&
    ['input','select','textarea'].includes(children.type) && explanation
    ? cloneElement(children,{
      ...(!children.props['aria-label']&&!children.props['aria-labelledby']&&{'aria-labelledby':name}),
      'aria-describedby':[children.props['aria-describedby'],description].filter(Boolean).join(' '),
    }) : children
  return <label className={'field ' + className}>
    <span id={name}>{label}</span>{input}{explanation && <small id={description}>{explanation}</small>}
  </label>
}

export function Help({ text }: { text: string }) {
  const id = useId()
  return <span className="inline-help">
    <button type="button" aria-label="Пояснение" aria-describedby={id}><HelpCircle size={14}/></button>
    <span id={id} role="tooltip">{text}</span>
  </span>
}

export function NumberField({ label, hint, value, onChange, min, max, step = 1, disabled = false, className }: {
  label: ReactNode, hint?: ReactNode, value: number, onChange: (value: number) => void,
  min?: number, max?: number, step?: number | 'any', disabled?: boolean, className?: string
}) {
  return <Field label={label} hint={hint} className={className}>
    <input type="number" required step={step} min={min} max={max} disabled={disabled} value={Number.isFinite(value) ? value : ''}
      onChange={event => onChange(event.currentTarget.valueAsNumber)} />
  </Field>
}

export function Toggle({ checked, onChange, children, disabled, hint }: Basic & {
  checked: boolean, onChange: (value: boolean) => void, disabled?: boolean, hint?: string,
}) {
  const explanation=hint ?? (typeof children==='string' && Object.hasOwn(fieldHints,children) ? fieldHints[children] : null)
  const name=useId(), description=useId()
  return <label className="toggle">
    <input type="checkbox" checked={checked} disabled={disabled} onChange={e => onChange(e.currentTarget.checked)}
      aria-labelledby={name} aria-describedby={explanation ? description : undefined}/>
    <span><span id={name}>{children}</span>{explanation && <small id={description}>{explanation}</small>}</span>
  </label>
}

export function TabBar<T extends string>({ tabs, value, onChange, label }: {
  tabs: readonly [T, ReactNode][], value: T, onChange: (value: T) => void, label: string
}) {
  return <div className="tabbar" role="group" aria-label={label}>
    {tabs.map(([id, title]) => <button type="button" key={id} aria-pressed={value === id} onClick={() => onChange(id)}>{title}</button>)}
  </div>
}

export function Modal({ title, onClose, actions, children, className = '' }: SectionProps & { onClose: () => void }) {
  const id = useId()
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const el = dialog.current!
    el.showModal()
    el.querySelector<HTMLElement>('[data-focus]')?.focus()
    return () => el.close()
  }, [])
  return <dialog ref={dialog} className={'modal ' + className} aria-labelledby={id}
    onCancel={e => { e.preventDefault(); onClose() }} onClick={e => { if (e.target === e.currentTarget) onClose() }}>
    <div className="modal-body">
      <header className="split"><h2 id={id}>{title}</h2><Button icon={X} title="Закрыть" variant="ghost" onClick={onClose}/></header>
      <div className="modal-content">{children}</div>
      {actions && <footer className="row">{actions}</footer>}
    </div>
  </dialog>
}

export function CopyButton({ text, label }: { text: string, label?: string }) {
  const { toast } = useStudio()
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    if (!copied) return
    const id = setTimeout(() => setCopied(false), 1400)
    return () => clearTimeout(id)
  }, [copied])
  return <Button variant="ghost" icon={copied ? Check : Copy} title={copied ? 'Скопировано' : 'Скопировать'} onClick={async () => {
    try {
      await navigator.clipboard.writeText(text)
      setCopied(true)
    } catch {
      toast('Не удалось скопировать текст. Выделите его и нажмите Ctrl+C.', 'error')
    }
  }}>{label}</Button>
}

export function Reveal({ path, label }: { path?: string, label?: string }) {
  const { run, busy } = useAction()
  if (!path) return null
  if (!window.forge) return <CopyButton text={path} label={label ? 'Скопировать путь' : undefined} />
  return <Button variant="ghost" icon={FolderOpen} title={'Показать в проводнике\n' + path} busy={busy} onClick={() => run(() => window.forge!.reveal(path))}>{label}</Button>
}

export function PathInput({ value, onChange, kind = 'file', placeholder, label }: {
  value: string, onChange: (s: string) => void, kind?: 'file' | 'folder', placeholder?: string, label: string
}) {
  const { run, busy } = useAction()
  return <div className="path-field">
    <Field label={label}><input value={value} onChange={e => onChange(e.target.value)} placeholder={placeholder}/></Field>
    {window.forge && <Button icon={FolderOpen} title={kind === 'file' ? 'Выбрать файл' : 'Выбрать папку'} busy={busy} onClick={() => run(async () => {
      const [selected] = await window.forge!.pick(kind)
      if (selected) onChange(selected)
    })}/>}
  </div>
}

export function ItemField({ label, kind, value, onChange, filter, optional, hint, disabled }: {
  label: string, kind: ItemKind, value: string, onChange: (id: string) => void, filter?: (item: Item) => boolean,
  optional?: string, hint?: ReactNode, disabled?: boolean
}) {
  const { state } = useStudio()
  const options = byKind(state.items, kind).filter(item => !filter || filter(item))
  return <Field label={label} hint={hint}>
    <select value={value} disabled={disabled} required={!optional} onChange={e => onChange(e.currentTarget.value)}>
      <option value="" disabled={!optional}>{optional || (options.length ? 'Выберите из списка' : 'Пока нет подходящих объектов')}</option>
      {options.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
    </select>
  </Field>
}

export function Status({ value, children }: Basic & { value: keyof typeof statusText }) {
  return <span className={'status status-' + value}><i aria-hidden="true"/>{children || statusText[value]}</span>
}

export function Meter({ value, label, tone }: { value?: number | null, label: string, tone?: string }) {
  if (value == null || !Number.isFinite(value)) return null
  const percent = Math.max(0, Math.min(100, value * 100))
  return <div className={'meter ' + (tone || '')} role="progressbar" aria-valuenow={Math.round(percent)} aria-label={label}>
    <div style={{ transform: 'scaleX(' + percent / 100 + ')' }}/>
  </div>
}

export function Readings({ rows, className = '' }: { rows: [ReactNode, ReactNode][], className?: string }) {
  return <dl className={'readings ' + className}>
    {rows.map(([key, value], i) => <div key={i}><dt>{key}</dt><dd>{value ?? 'Нет данных'}</dd></div>)}
  </dl>
}

export function JobProgress({ id, action, compact }: { id?: string, action?: (item: Item) => ReactNode, compact?: boolean }) {
  const { state, go } = useStudio()
  const job = state.jobs.find(row => row.id === id)
  if (!job) return null
  const item = state.items.find(row => row.id === job.result?.item_id)
  return <div className={'job-progress ' + (compact ? 'compact' : '')}>
    <div className="split">
      <div className="row"><Status value={job.status}/><span className="muted">{kindText[job.kind] || job.name}</span></div>
      <Button variant="ghost" onClick={() => go('queue', job.id)}>Задача<ChevronRight/></Button>
    </div>
    {active(job) && <>
      <Meter value={job.progress} label={job.name}/>
      <div className="split small secondary"><span>{job.stage || job.name}</span>
        <span>{job.progress != null && num(job.progress * 100, 1) + ' %'}</span>
      </div>
    </>}
    {job.error && <Notice tone="error">{job.error}</Notice>}
    {item && job.status === 'completed' && <div className="row">
      {action ? action(item) : <Button onClick={() => go(itemRoute[item.kind], item.id)}>{'Открыть «' + item.name + '»'}</Button>}
      <Reveal path={item.path}/>
    </div>}
  </div>
}

export function EditDetails({ record, onClose }: { record: Item | Job, onClose: () => void }) {
  const { refresh, toast } = useStudio()
  const { run, busy, error } = useAction()
  const [name, setName] = useState(record.name)
  const [tags, setTags] = useState((record.tags || []).join(', '))
  const [notes, setNotes] = useState(record.notes || '')
  function save() {
    run(async () => {
      await api('update', { id: record.id, name: name.trim(), notes, tags: tags.split(',').map(t => t.trim()).filter(Boolean) })
      await refresh()
      toast('Изменения сохранены')
      onClose()
    })
  }
  return <Modal title="Сведения" onClose={onClose} actions={<Button variant="primary" busy={busy} disabled={!name.trim()} onClick={save}>Сохранить</Button>}>
    <div className="stack">
      <Field label="Название"><input data-focus value={name} onChange={e => setName(e.target.value)}/></Field>
      <Field label="Метки" hint="Через запятую"><input value={tags} onChange={e => setTags(e.target.value)}/></Field>
      <Field label="Заметки"><textarea rows={5} value={notes} onChange={e => setNotes(e.target.value)}/></Field>
      <div className="muted small">Создано {dateTime(record.created)}</div>
      {error && <Notice tone="error">{error}</Notice>}
    </div>
  </Modal>
}
