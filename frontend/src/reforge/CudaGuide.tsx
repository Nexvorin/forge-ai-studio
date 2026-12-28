import { useState } from 'react'
import { Gpu } from 'lucide-react'
import { useStudio } from '../studio'
import { Button, Modal } from '../ui'

// Keep the training draft on screen. Opening this guide never runs setup or a probe.
export function CudaGuide({ always = false }: { always?: boolean }) {
  const { state: { hardware } } = useStudio()
  const [open, setOpen] = useState(false)
  if (!always && (!hardware.cpu_only || !hardware.gpus.length)) return null
  return <>
    <Button variant="ghost" className="link" icon={Gpu} aria-haspopup="dialog" onClick={()=>setOpen(true)}>
      {hardware.cpu_only ? 'Как подключить CUDA' : 'Как выбрать GPU или CPU'}
    </Button>
    {open && <Modal title="Ускорение NVIDIA" onClose={()=>setOpen(false)}>
      <div className="stack" data-testid="cuda-guide">
        <p>{hardware.cpu_only
          ? 'Сейчас активна сборка PyTorch для CPU. Студия может показывать температуру и память видеокарты даже без поддержки вычислений на ней.'
          : 'Подключённая среда поддерживает CUDA. Перед выбором видеокарты проверьте, что вычисления на ней доступны.'}</p>
        {hardware.cpu_only && <section className="stack tight">
          <h3>Добавьте CUDA к установленной студии</h3>
          <p>Завершите задачи и закройте студию. Снова откройте установщик Forge AI Studio 0.3.0, отметьте NVIDIA CUDA 13.2 и выберите папку с установленным приложением этой версии. Подтвердите добавление.</p>
          <small>Мастер проверит 15 пакетов с серверов PyTorch и PyPI, включая PyTorch для CUDA и cuDNN. Загрузка занимает 2,26 ГБ. На диске нужно ещё 10 ГиБ. Требуется совместимый драйвер NVIDIA.</small>
        </section>}
        <section className="stack tight">
          <h3>Проверьте вычисления</h3>
          <p>Откройте «Оборудование» на главной странице и нажмите «Проверить GPU». Дождитесь отметки «Пройдено» для FP32. В настройках нового обучения выберите видеокарту в поле «Устройство».</p>
        </section>
        <section className="stack tight">
          <h3>Вернитесь на CPU при необходимости</h3>
          <p>Выберите CPU в поле «Устройство» перед новым запуском. Проверьте также «Настройки → Ресурсы». Удалять CUDA не требуется. Если дополнительная среда не запустится, студия попробует открыть базовую среду CPU.</p>
        </section>
      </div>
    </Modal>}
  </>
}
