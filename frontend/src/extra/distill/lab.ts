import { createContext, useContext } from 'react'
import type { Dict, Item, Job } from '../../studio'

export const tabLabels = {overview:'Обзор', teachers:'Учителя', students:'Ученики', program:'Программа', generate:'Генерация', review:'Проверка', train:'Обучение', compare:'Сравнение', diagnose:'Слабые стороны', history:'История', options:'Настройки'} as const
export type Tab = keyof typeof tabLabels
export const tabs = Object.keys(tabLabels) as Tab[]

export const profiles = [
  ['Первый эксперимент', 'Научить модель отвечать на короткие повседневные вопросы простыми русскими предложениями.', 50, 'Вопрос и ответ'],
  ['Улучшение диалога', 'Поддерживать естественный диалог, уточнять детали и сохранять смысл предыдущей реплики.', 5000, 'Многоходовой диалог'],
  ['Школьный помощник', 'Объяснять физику, математику, русский язык и информатику на уровне восьмого класса. Проверять единицы измерения.', 500, 'Задача по математике'],
  ['Python-помощник', 'Пояснять переменные, циклы и функции Python. Находить ошибки и предлагать простые исправления.', 500, 'Программирование'],
  ['Универсальная дистилляция', 'Постепенно развить общение, понимание контекста, рассуждение и решение задач.', 1000, 'Вопрос и ответ'],
  ['Целевое улучшение', 'Отработать следование инструкциям и устранить ошибки в слабых категориях, сохранив прежние навыки.', 200, 'Несколько условий'],
  ['MyAI-70M-Distill-v1', 'Обучить MyAI кратким ответам на русском с учётом контекста 512 токенов. Начать с проверочного набора.', 50, 'Краткое объяснение'],
] as const

export function stage(topic: string, count: number, task = 'Вопрос и ответ', level = 1) {
  return { topic, count, task, level, weight: 1, steps: 20, lr: .0001, repeats: 1,
    subtopic: '', skill: '', criterion: 'Ответ соответствует заданию и не содержит повторов', length: '' }
}

export function curriculum(count: number) {
  const rows = [
    stage('Приветствия и простые вопросы', 0),
    stage('Короткий разговор', 0, 'Перефразирование', 2),
    stage('Понимание текста', 0, 'Краткое объяснение', 3),
    stage('Диалог в контексте', 0, 'Многоходовой диалог', 4),
    stage('Прикладные задачи', 0, 'Задача по математике', 5),
  ]
  return rows.map((row,i) => ({ ...row, count: Math.floor(count / 5) + Number(i < count % 5) }))
}

export function setup(index: number, student = '', teacher = ''): Dict {
  const [profile, goal, count, task] = profiles[index]
  const plan = index === 4 ? curriculum(count) : [stage(profile, count, task)]
  return { profile, name: profile, count, teachers: teacher ? [teacher] : [], student, goal, plan, fixed: '',
    language: document.documentElement.lang === 'en' && index !== 6 ? 'en' : 'ru', context: 0, source_chars: 1500, short_pct: 75, diversity: 1, seed: 42, method: 'sequence',
    variants: 1, sources: [], license_confirmed: false, checkpoint: 'last', min_tokens: 1, max_tokens: 0,
    test_count: 22, final_count: 22, budget:{seconds:10800, tokens: Math.max(25000, count*350), disk_gb:8,
      cycles:1, failures:3, min_gain:.01, energy_kwh: null} }
}

export const method = (p: Dict) => p.method === 'multi' ? 'Выбор ответа' : 'По тексту ответов'
export const available = (value: unknown) => value == null ? 'Не проверено' : value ? 'Да' : 'Нет'
export const stageName: Record<string, string> = { created:'Программа готова', review:'Проверка данных', packed:'Набор готов', trained:'Ученик обучен' }
export const statuses: Record<string, string> = { all:'Все', pending:'К проверке', accepted:'Приняты', invalid:'Не прошли фильтр',
  rejected:'Отклонены', disputed:'Спорные', deferred:'Отложены', error:'Ошибки' }

export type Lab = {
  tab: Tab, show: (tab: Tab) => void, study?: Dict, draft: Dict, update: (patch: Dict) => void, fresh: (index: number) => void,
  fork: (changes?: Dict) => void, select: (id:string) => void, save: () => void,
  activeTeacher?: Dict, teacherList: Dict[], installation: Dict, student?: Item, stats: Dict, usage: Dict, studies: Dict[],
  choices: Dict, jobs: Job[], current?: Job, launch: (kind:string, name:string, params?:Dict) => void,
  reload: () => void, busy: boolean, task: (fn: () => Promise<unknown>) => void, chooseTeacher: (id:string) => void
}
export const LabContext = createContext<Lab | null>(null)
export const useLab = () => useContext(LabContext)!
