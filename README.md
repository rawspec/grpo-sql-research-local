# GRPO SQL Research

Локальный эксперимент по русскоязычному Text-to-SQL. Модель получает вопрос и схему синтетической банковской БД. QLoRA GRPO обучает LoRA-адаптер с наградами за формат, исполнимый SQL и совпадение результата с эталоном. Совпадение проверяется на двух снимках SQLite с одной схемой и разными данными.

## Результат на 100 отложенных вопросах

| Метрика | Результат |
| --- | ---: |
| Совпадение результата SQL на обоих снимках | **1 / 100** |
| SQL успешно выполнен | **14 / 100** |
| Соблюдён формат `<think>` / `<sql>` | **87 / 100** |

Оценён `Qwen/Qwen2.5-0.5B-Instruct` с итоговым адаптером после 30 шагов GRPO full. Разбиение содержит 600 обучающих и 100 отложенных вопросов без пересечения семейств SQL. Самая частая причина ошибок на валидации — ошибки SQLite (78 ответов). Сопоставимый GPU-прогон базовой модели не проводился, поэтому результат описывает итоговый адаптер. [Метрики](results/long/evaluation/metrics.json) · [Все ответы](results/long/evaluation/predictions_grpo_full.jsonl) · [Адаптер](adapter/)

## Что проверено

- **Локальный запуск.** Windows 11 Pro, RTX 5060 с 8151 МиБ VRAM, Python 3.12.16 и PyTorch 2.14.1 + CUDA 13.0. Матричное умножение выполнено на `cuda:0`, все 24 теста прошли. [Окружение](results/environment/)
- **Диагностика нулевой награды.** В исходном трёхшаговом прогоне KV-кэш переиспользовался во всех трёх вызовах генерации. Получены четыре `SELECT` без тегов с ошибками SQLite и два текстовых ответа. `reward`, `reward_std` и `completions/clipped_ratio` были нулевыми. Сохранённый адаптер загрузился в отдельном процессе. [Ответы тренера](results/smoke/rollouts.jsonl) · [Лог обучения](results/smoke/training.json) · [Кэш](results/smoke/cache.json)
- **Эксперимент с промптом.** Вариант с одной парой реплик в качестве примера поднял `reward` по шагам до 0,10, 0,10 и 0,15. На первом шаге обнаружен `NaN` нормы градиента, на следующих двух шагах нормы были конечными. Для длинного обучения и оценки применялся один и тот же промпт. [Короткая проверка](results/diagnostic-chat/training.json) · [Промпт](scripts/run_local.py)
- **Обучение.** 30 шагов за 11 минут 48 секунд, сохранение каждые 10 шагов. Средние `reward`, `reward_std` и `completions/clipped_ratio` составили 0,142, 0,097 и 15%. Награду дали формат и исполнимость SQL. Тензоры итогового адаптера совпадают с тензорами `checkpoint-30`. [Сводка обучения](results/long/training-summary.json) · [Настройки](results/long/run-config.json) · [Чекпоинты для продолжения](https://github.com/rawspec/grpo-sql-research-local/releases/tag/windows-grpo-30)

## Сравнение предыдущей модели с Qwen2.5-1.5B

Новая оценка использует те же 100 validation-вопросов и два SQLite-снимка. Base у новой модели совпал с эталонным результатом в 19 случаях; после 30 шагов GRPO от Base — в 21. Доля исполнимого SQL выросла с 71% до 82%, формат — с 21% до 99%. SFT на 600 примерах поднял формат до 98%, но уронил точное совпадение до 4%, поэтому GRPO запускался от Base.

| Этап | Точное совпадение | Исполнимый SQL | Формат |
| --- | ---: | ---: | ---: |
| Предыдущая Qwen2.5-0.5B + GRPO | 1 / 100 | 14% | 87% |
| Qwen2.5-1.5B Base | 19 / 100 | 71% | 21% |
| Qwen2.5-1.5B SFT | 4 / 100 | 38% | 98% |
| Qwen2.5-1.5B GRPO от Base | 21 / 100 | 82% | 99% |

[Полный отчет](results/qwen2.5-1.5b-comparison/REPORT.md) · [Сравнение метрик](results/qwen2.5-1.5b-comparison/model_comparison.png) · [Динамика обучения](results/qwen2.5-1.5b-comparison/training_dynamics.png) · [Ответы и метрики](results/qwen2.5-1.5b-comparison/)

Старый 0.5B результат использовал few-shot prompt, поэтому сравнение моделей служит ориентиром; прямое сравнение Base/SFT/GRPO для 1.5B идет на одинаковых условиях.

```powershell
$env:HF_HOME = "$PWD\.hf"
& $python -m src.run_comparison --model_name Qwen/Qwen2.5-1.5B-Instruct --max_samples 100 --sft_epochs 2 --grpo_steps 30
```

Продолжить сравнение после уже выполненных Base- и SFT-этапов можно так:

```powershell
& $python -m src.run_comparison --resume --grpo_init base --sft_adapter artifacts/qwen2.5-1.5b-comparison/sft_lora
```

Адаптеры и временные файлы сохраняются локально в `artifacts/qwen2.5-1.5b-comparison/` и не входят в репозиторий. Метрики, ответы, графики и `REPORT.md` находятся в `results/qwen2.5-1.5b-comparison/`. Этот запуск использует QLoRA 4-bit; веса модели автоматически скачиваются в `HF_HOME`.

## Воспроизведение

Команды выполняются в PowerShell из корня репозитория. Пример использует Python 3.12 и NVIDIA GPU, совместимую с PyTorch CUDA 13.0. Базовые веса скачиваются из Hugging Face при первом запуске.

```powershell
py -3.12 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install 'torch==2.14.1+cu130' --index-url https://download.pytorch.org/whl/cu130
& $python -m pip install -r requirements.txt
& $python -m pytest -q

$model = 'Qwen/Qwen2.5-0.5B-Instruct'
& $python scripts/observe_smoke.py --model_name $model --reward_mode full --dry_run --max_steps 3 --num_generations 2 --grad_accum 2 --max_completion_length 256 --output_dir runs/smoke/adapter --log_path runs/smoke/training.json
& $python scripts/run_local.py train_grpo --chat-example --model_name $model --reward_mode full --max_steps 30 --save_steps 10 --num_generations 2 --grad_accum 2 --max_completion_length 256 --output_dir runs/long/adapter --log_path runs/long/training.json
& $python scripts/run_local.py evaluate --chat-example --model_tag grpo_full --model_name $model --adapter_path adapter --max_samples 100 --batch_size 8 --max_new_tokens 256 --artifacts_dir runs/evaluation
```

Последняя команда оценивает адаптер из репозитория. Чтобы оценить адаптер собственного прогона, укажите `--adapter_path runs/long/adapter`. Точные версии зависимостей приведены в [снимке окружения](results/environment/installed-packages.txt). Ревизия и SHA-256 базовых весов указаны в [настройках запуска](results/long/run-config.json).

## Происхождение проекта

Исследовательский стенд и методика оценки взяты из исходного архива GRPO SQL Research. Работа в этой версии — воспроизведение локального GPU-эксперимента, проверка KV-кэша, разбор нулевой награды, проверка промпта с примером и оформление воспроизводимого отчёта.

[Руководство из исходного архива](docs/archive-guide.md) · [Учебные заметки](STUDY_GUIDE.md) · [Базовая модель Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
