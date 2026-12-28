import { Check } from 'lucide-react'
import './training.css'

type Props = { step: number, max: number, onStep: (n: number) => void }

export function StudySteps({ step, max, onStep }: Props) {
  return <nav className="study-steps" aria-label="Этапы проекта">
    {['Данные', 'Настройки', 'Обучение', 'Проверка'].map((name,index) => {
      const n = index + 1
      return <div key={n} className={n < step ? 'done' : n === step ? 'current' : ''}>
        <button type="button" aria-current={n === step ? 'step' : undefined}
          data-learn={'step-' + n} onClick={() => onStep(n)} disabled={n > max}>
          <span>{n < step ? <Check aria-label="Готово"/> : n}</span>{name}
        </button>
        {n < 4 && <i/>}
      </div>
    })}
  </nav>
}
