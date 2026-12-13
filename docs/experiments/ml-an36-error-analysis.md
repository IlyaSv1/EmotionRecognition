# Анализ ошибок классификации и эксперимент AN36

Дата проверки: 11.12.2026. База интеграции: `046a90843546ac9a03613847c5c70bba8a89b15a` (#48). Продолжение работ #16 и #26. Задача: определить частые ошибки на конкретных примерах, проверить способ улучшения, сравнить результаты до и после и описать оставшиеся ограничения.

## 1. Данные и методика

Командная выборка: 9 видео UTeMo, 27 эталонных лиц на отобранных кадрах (2 кадра/с), 24 сопоставлены с детекциями YuNet, 3 пропуска; одинаковое покрытие у всех моделей. Сопоставление по существующему `scripts/evaluate.py`. Accuracy matched = верные / сопоставленные, detection recall = сопоставленные / размеченные, end-to-end accuracy = верные / все размеченные. Macro-F1 усредняется по фиксированным семи классам с нулём для отсутствующих классов; метрика по объединению истинных и предсказанных классов приводится только отдельно. На размеченных кадрах false positives = 0; это не оценка ложных детекций на всех кадрах. Данные неоднократно использовались в разработке, поэтому это регрессионный бенчмарк, не TEST.

Предложено два уточнения разметки, которые оценивались отдельно без изменения `testdata/labels`:

| Видео | Кадр | Было → предложено | Влияние |
|---|---:|---|---|
| utemo_angry_actor8_002.mp4 | 105 | neutral → angry | лицо не сопоставлено; не влияет на Accuracy matched |
| utemo_surprise_actor3_009.mp4 | 120 | neutral → surprise | лицо сопоставлено; изменяется истинный класс |

Уточнения требуют согласования командой; исходная разметка остаётся основной для сопоставления с PR #34. Отдельная копия уточнённой разметки в [frozen-replay/labels_corrected](results/an36/frozen-replay/labels_corrected/).

## 2. Ошибки и способ улучшения

Сравнение на исходных кадрах, показаны все примеры, где хотя бы одна из моделей ошиблась по исходной или уточнённой разметке:

| Видео | Кадр | Исходный / уточнённый класс | Original | V35 | AN36 |
|---|---:|---|---|---|---|
| utemo_angry_actor7_001.mp4 | 76 | angry / angry | disgust | disgust | angry |
| utemo_angry_actor7_001.mp4 | 92 | angry / angry | disgust | angry | angry |
| utemo_angry_actor8_002.mp4 | 0 | neutral / neutral | sad | angry | neutral |
| utemo_disgust_actor9_004.mp4 | 0 | neutral / neutral | happy | neutral | neutral |
| utemo_surprise_actor3_009.mp4 | 120 | neutral / surprise | neutral | fear | fear |

Original часто путала Angry с Disgust (2 из 2 сопоставленных Angry); на целевом Mixkit-видео neutral ошибочно доминировали Sad и Angry. V35 частично исправила эти сценарии, но сохранялись Angry→Disgust и Neutral→Angry. AN36 исправила два оставшихся промаха V35 на командной разметке. Последняя ошибка — кадр 120 видео surprise_actor3_009: Fear вместо Neutral (исходная разметка) или Surprise (уточнённая).

AN36 использует замороженный ENet-B2, 1408 признаков, линейную голову V55.10 и residual AN из V55.36. Голова выдаёт вероятности p по 7 классам. Коррекция применяется только когда два лидирующих класса — Angry и Neutral. К логарифму отношения их вероятностей добавляется линейная функция признаков; sigmoid перераспределяет суммарную вероятность пары. Остальные пять вероятностей сохраняются. Коррекция принимается только если победитель меняется внутри пары; иначе возвращаются исходные вероятности. FS не используется. Изменения Angry→Disgust относительно V35 нельзя приписывать residual AN: V55.10 также отличается от V35. На уточнённой разметке V55.10 дала 22/24, AN36 — 23/24. Это разделяет вклад базовой головы и residual на данном наборе.

### Обучение и ограничения выбора

По [training_report.json](results/an36/training/training_report.json) V55.10: seed 5509, delta L2 0,25, anchor KL 2,0, max_iter 60, фиксированные TRAIN-подвыборки, доменные веса KDEF 1,0 и видео 0,5. Смещение V35 уже входит в bias. Для AN residual ([fit_report.json](results/an36/training/fit_report.json)): 350 TRAIN-примеров (166 angry, 184 neutral; 320 KDEF, 19 UTeMo, 11 CREMA-D), ridge 1,0, bias ridge 0,1. Отчёт фиксирует исключение актёров командной выборки из нового обучения UTeMo, но базовая голова обучалась ранее. OOF residual AN: 6 исправлений, 2 потери; FS: 2 и 2; AN+FS: 8 и 4. Это не независимый тест всей модели.

| Повторно используемый DEV | V35 верно | V55.10 верно | V35 Macro-F1 present | V55.10 Macro-F1 present |
|---|---:|---:|---:|---:|
| KDEF | 189/210 | 190/210 | 0,8997 | 0,9041 |
| UTeMo | 85/253 | 83/253 | 0,2314 | 0,2352 |
| CREMA-D | 483/598 | 482/598 | 0,7667 | 0,7667 |

Эти результаты относятся к V55.10, а не к итоговой AN36; они показывают, что выигрыш не универсален. Нет полного независимого TEST и полного архива V37–V55 в данном пакете. Не заявляется прохождение глобальных критериев допуска или готовность заменить модель по умолчанию.

## 3. Качество на командной выборке

| Метрика | Original | V35 | AN36 |
|---|---:|---:|---:|
| Верно (исходная разметка) | 20/24 | 21/24 | 23/24 |
| Accuracy matched | 83,33% | 87,50% | 95,83% |
| Macro-F1 (7 классов) | 0,511738 | 0,609462 | 0,708075 |
| Detection recall | 88,89% | 88,89% | 88,89% |
| End-to-end accuracy | 74,07% | 77,78% | 85,19% |
| Верно (уточнённая разметка) | 19/24 | 21/24 | 23/24 |
| Accuracy matched (уточнённая) | 79,17% | 87,50% | 95,83% |
| Macro-F1 (7 классов, уточнённая) | 0,456698 | 0,568027 | 0,666667 |
| End-to-end accuracy (уточнённая) | 70,37% | 77,78% | 85,19% |

AN36 относительно V35: +8,33 п.п. Accuracy, +0,0986 Macro-F1 по исходной разметке, ошибки 3→1. Fear и Happy отсутствуют в истинных метках. В уточнённой разметке Recall Angry 2/2, Disgust 3/3, Neutral 11/11, Sad 6/6, Surprise 1/2. Нельзя обобщать эти значения на все классы. Macro-F1 по объединению представленных и предсказанных классов AN36: 0,8261 (исходная) и 0,7778 (уточнённая); не смешивать с fixed-7.

Полные матрицы ошибок: [JPEG-отчёты](results/an36/pre-integration/) и [отчёты интеграции](results/an36/integration/).

## 4. Проверка сценария #16 и JPEG

На `mixkit_neutral_011.mp4` (33 лица): Original — neutral 2, sad 25, angry 6; V35 — neutral 26, sad 4, angry 3; AN36 — neutral 33. Это распределение предсказаний известного видео, не независимая accuracy.

Для 24 фиксированных BGR crops JPEG quality 75/50/25 и clean: 20/24, 21/24, 23/24 соответственно для Original, V35, AN36 при каждом уровне; ни одного изменения класса внутри каждой модели. Хеши пикселей различаются между условиями и совпадают между моделями. JPEG-проверка выполнена до интеграции; сжатие после детекции не проверяет устойчивость YuNet, декодера, размытие или плохое освещение.

## 5. Производительность

Windows 11, AMD Ryzen 7 4800H (исторический стенд #34; текущий JSON фиксирует AMD Family 23 Model 96, 16 logical CPU), Python 3.13.1, PyTorch 2.15.0+cpu, OpenCV 5.0.0, SciPy 1.18.1 (интеграция), 8 потоков PyTorch. 12 идентичных crops, SHA-256 `0ca03ded59a620971f917ce3a34bbf62e721d53e3934e2977d5be4b64d2e259c`. Показатели ниже разделены по протоколам, не выбираются лучшие отдельные запуски.

### 5.1. Контрольный ML-бенчмарк на интегрированном коде

4 цикла, 4 режима в сбалансированном порядке, каждый в новом процессе, 60 вызовов на batch 1 и 60 на batch 4 в каждом запуске (1920 всего). Медиана четырёх отдельных измерений; P95 — медиана четырёх per-process P95, не pooled P95. Относительные изменения — медианы попарных процентов, а не отношение медиан. Полный [comparison.md](results/an36/control/comparison.md).

PASS: same input, source, environment and protocol in all 16 runs.
PASS: AN36 class parity across all timed batches; max confidence delta 0.

Median of four per-process measurements (not a pooled P95):

| Metric | Original | V35 | Adapter | Integrated | Integrated vs Adapter | Integrated vs V35 |
|---|---:|---:|---:|---:|---:|---:|
| Setup + first predict (s) | 0.719 | 0.762 | 1.015 | 1.029 | +0.64% | +35.88% |
| Setup (s) | 0.000 | 0.000 | 0.262 | 0.000 | n/a | n/a |
| First predict only (s) | 0.719 | 0.762 | 0.753 | 1.029 | +35.73% | +35.88% |
| Batch 1 mean (ms) | 42.211 | 43.121 | 43.607 | 42.858 | -2.56% | +0.28% |
| Batch 1 median (ms) | 42.020 | 42.831 | 43.721 | 42.987 | -2.47% | +1.03% |
| Batch 1 P95 (ms) | 46.373 | 47.643 | 47.685 | 47.137 | -2.45% | -0.78% |
| Batch 1 faces/s | 23.691 | 23.192 | 22.933 | 23.334 | +2.63% | -0.27% |
| Batch 4 mean (ms) | 154.769 | 161.829 | 157.027 | 160.712 | +2.13% | -1.81% |
| Batch 4 median (ms) | 153.944 | 158.511 | 156.624 | 156.467 | +0.12% | -1.61% |
| Batch 4 P95 (ms) | 165.511 | 183.706 | 170.765 | 184.971 | +8.74% | -3.88% |
| Batch 4 faces/s | 25.845 | 24.759 | 25.474 | 24.923 | -1.90% | +1.88% |
| Peak Python RSS (MiB; ML only) | 657.465 | 657.303 | 657.330 | 657.682 | +0.06% | +0.08% |

Per-round batch 1 mean / P95 (ms):

| Round | Original | V35 | Adapter | Integrated | Integrated vs Adapter (mean) |
|---|---:|---:|---:|---:|---:|
| 1 | 41.91 / 45.69 | 41.77 / 45.55 | 43.35 / 48.06 | 42.26 / 45.92 | -2.53% |
| 2 | 41.82 / 46.38 | 43.46 / 46.92 | 43.86 / 47.28 | 42.50 / 47.07 | -3.10% |
| 3 | 42.51 / 46.37 | 43.94 / 49.84 | 43.28 / 47.31 | 43.74 / 47.21 | +1.07% |
| 4 | 44.98 / 50.08 | 42.78 / 48.37 | 44.37 / 49.69 | 43.21 / 47.46 | -2.60% |

Relative changes are medians of paired per-round percentage changes, not ratios of column medians.
ML-only diagnostic; no video throughput or whole-pipeline RAM/CPU measurement. First-call time excludes common imports and crop collection. Cold combined includes mode-specific setup. No independent accuracy or significance claim.

Предыдущее ухудшение batch 1 на +12,38% относительно V35 не воспроизвелось: контрольный результат +0,28%, P95 −0,78%, batch 4 mean −1,81%. Это не доказательство статистической эквивалентности. Подготовка + первый вызов AN36 занимает 1,029 с против 0,762 с у V35; Adapter 1,015 с. Разный учёт подготовки объясняет часть различий первого вызова; точная причина первоначальных колебаний не установлена. Пиковая память ML-процесса — накопленный RSS процесса, не только параметры модели.

### 5.2. Интегрированный файловый видеопайплайн

100 измеряемых вызовов на batch 1 и 4 на модель, три прогона одного видео на модель (33 кадра и 33 лица), SHA видео `e3ae937d4e249587b5cae7b5ae52097a2127686da7b2fa640bb26f72426afe7a`. [Исходная таблица](results/an36/integrated-benchmark/comparison.md).

| Metric | Original | V35 | AN36 | AN36 vs V35 (%) |
|---|---:|---:|---:|---:|
| First predict incl. model load (s) | 0.73 | 0.75 | 1.17 | +54.88 |
| Batch 1 mean (ms) | 41.93 | 43.94 | 49.38 | +12.38 |
| Batch 1 median (ms) | 41.93 | 43.61 | 45.96 | +5.39 |
| Batch 1 P95 (ms) | 46.27 | 50.02 | 67.31 | +34.56 |
| Batch 1 faces/s | 23.85 | 22.76 | 20.25 | -11.02 |
| Batch 4 mean (ms) | 154.87 | 158.47 | 157.02 | -0.92 |
| Batch 4 median (ms) | 154.50 | 157.35 | 156.91 | -0.28 |
| Batch 4 P95 (ms) | 174.25 | 178.50 | 165.51 | -7.27 |
| Batch 4 faces/s | 25.83 | 25.24 | 25.48 | +0.92 |
| Video mean (s) | 6.52 | 6.04 | 6.12 | +1.24 |
| Video frames/s | 5.06 | 5.46 | 5.40 | -1.23 |
| Video CPU (%) | 65.71 | 68.57 | 67.66 | -1.33 |
| Video CPU time total (s) | 205.67 | 198.83 | 198.62 | -0.10 |
| Peak process RAM (MiB) | 797.86 | 852.82 | 867.70 | +1.75 |
| Source duration/wall ratio | 2.47 | 2.67 | 2.63 | -1.23 |

original: 33 frames, 33 faces; prediction counts: {'sad': 25, 'angry': 6, 'neutral': 2}
v35: 33 frames, 33 faces; prediction counts: {'neutral': 26, 'sad': 4, 'angry': 3}
an36: 33 frames, 33 faces; prediction counts: {'neutral': 33}

Относительно V35 среднее время видео +1,24%, пик RAM +1,75%. CPU и RSS относятся к процессу Python, CPU дочернего FFmpeg не учтён; wall включает обработку видео. Это не HTTP-бенчмарк и не нагрузка 20 потоков. Исторический бенчмарк до интеграции хранится отдельно ([comparison.md](results/an36/pre-integration/comparison.md)): Original/V35/Adapter AN36, старый код MVP `8a6be31`. На нём AN36 batch 1 = 42,67 мс, batch 4 = 156,36 мс, видео = 6,10 с, RAM = 811,74 МиБ. Между прогонами менялись реализация и версия приложения, поэтому причинное сравнение старых и новых значений не выполняется.

## 6. Интеграция и функциональные проверки

- AN36 — отдельный CPU-only opt-in модуль, проверка SHA-256 обоих весов, классов, размеров/конечности массивов и fingerprint backbone. Original остаётся по умолчанию, V33/V35 сохранены, новая логика не требует изменения интерфейса `predict`.
- По локальному выводу pytest: 65 ML/GPU тестов, 169 тестов всего (25 новых AN36); 12 существующих предупреждений Starlette. Реальный GPU AN36 не тестировался и не поддерживается.
- Девять видео, 76 кадров, 72 сопоставленные детекции: классы совпали 72/72 с frozen replay; максимальная разница confidence 2,98023224e-7 при допуске 1e-5. Это эквивалентность на проверенных входах, не accuracy. Финальная интегрированная оценка: 23/24.
- Потоковая проверка: два локальных MP4, 12 с, CPU 8 потоков, stream FPS=2, STREAM_BATCH=4. 28 state + 22 frame events, оба источника stopped, error events=0. На источник 11 обработанных / 23 отобранных кадров, 12 пропусков. Всего 21 лицо; 21 событие batch=1, одно batch=0. Межпоточный batch>1 не наблюдался. Первый inference 6399,70 мс; остальные непустые вызовы 44,13–66,91 мс. Возможное влияние холодного запуска на пропуски не установлено причинно. Журнал: [events.jsonl](results/an36/stream/events.jsonl). Это функциональный, не нагрузочный тест и не проверка точности потока.

## 7. Воспроизведение

Из корня репозитория в активном окружении проекта.
Веса AN36 находятся в каталоге `models/an36/`.
Для воспроизведения экспериментов необходимы отдельно полученные видео;
см. [docs/ml.md](../ml.md), `testdata/README.md`. Скрипты в `scripts/an36/` — копии использованных скриптов, без изменения математической логики. Результаты архивных протоколов относятся к исходному коду соответствующего запуска. Для исторических JPEG и adapter-замеров использовать отдельную чистую копию на `8a6be31`, не откатывать рабочую ветку. В этом пакете нет скриптов и кешей полного повторного обучения.

```powershell
$repo = (Get-Location).Path
$raw = (Resolve-Path (Read-Host "Каталог testdata/raw с utemo и mixkit")).Path
$head = (Resolve-Path '.\models\an36\candidate_head.npz').Path
$pair = (Resolve-Path '.\models\an36\pair_residuals.npz').Path
$v35 = (Resolve-Path '.\models\v35\epoch_11.npz').Path
$video = Join-Path $raw 'mixkit\mixkit_neutral_011.mp4'
$scripts = Join-Path $repo 'scripts\an36'
$out = Join-Path $repo ('.runtime/an36_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path "$out/bench", "$out/predictions" -Force | Out-Null
foreach ($mode in @('original','v35','an36')) {
    python "$scripts/benchmark_ml_integrated.py" --repo $repo --mode $mode --video $video --weights $v35 --head $head --pair $pair --threads 8 --calls 100 --video-repeats 3 --out "$out/bench/benchmark-$mode.json"
    if ($LASTEXITCODE -ne 0) { throw "benchmark failed: $mode" }
}
python "$scripts/benchmark_ml_integrated.py" --compare "$out/bench"
if ($LASTEXITCODE -ne 0) { throw 'comparison failed' }
python "$scripts/benchmark_an36_control.py" --repo $repo --video $video --weights $v35 --head $head --pair $pair --threads 8 --calls 60 --out "$out/control"
if ($LASTEXITCODE -ne 0) { throw 'control failed' }

$ref = Join-Path $repo 'docs/experiments/results/an36/frozen-replay'
Remove-Item Env:EMOTION_ML_V33_WEIGHTS, Env:EMOTION_ML_V35 -ErrorAction SilentlyContinue
$env:EMOTION_DEVICE='cpu'
$env:EMOTION_TORCH_THREADS='8'
$env:EMOTION_ML_AN36_HEAD=$head
$env:EMOTION_ML_AN36_PAIR=$pair
try {
    foreach ($f in (Get-ChildItem "$ref/AN36" -Filter '*.json' | Sort-Object Name)) {
        python -m app.video_demo (Join-Path "$raw/utemo" ($f.BaseName + '.mp4')) "$out/predictions/$($f.BaseName).mp4"
        if ($LASTEXITCODE -ne 0) { throw "video failed: $f" }
    }
    python "$scripts/verify_an36_integration.py" --reference "$ref/AN36" --actual "$out/predictions" --out "$out/equivalence.json"
    if ($LASTEXITCODE -ne 0) { throw 'equivalence failed' }
    python -m scripts.evaluate --pred-dir "$out/predictions" --label-dir '.\testdata\labels' --out "$out/report-original.json"
    if ($LASTEXITCODE -ne 0) { throw 'evaluation failed' }
    python -m scripts.evaluate --pred-dir "$out/predictions" --label-dir "$ref/labels_corrected" --out "$out/report-corrected.json"
    if ($LASTEXITCODE -ne 0) { throw 'corrected evaluation failed' }
    $env:EMOTION_STREAM_BATCH='4'
    $env:EMOTION_STREAM_FPS='2'
    python -m app.stream_demo $video (Join-Path "$raw/mixkit" 'mixkit_angry_couple_001.mp4') --seconds 12 --output "$out/stream"
    if ($LASTEXITCODE -ne 0) { throw 'stream failed' }
} finally {
    Remove-Item Env:EMOTION_ML_AN36_HEAD, Env:EMOTION_ML_AN36_PAIR, Env:EMOTION_STREAM_BATCH, Env:EMOTION_STREAM_FPS -ErrorAction SilentlyContinue
}
python -m pytest -o addopts="" -q
```

Исторический JPEG-протокол: в отдельной копии на `8a6be31` при тех же `$raw`, `$head`, `$pair` и соответствующем V35 использовать `check_ml_input_quality_three_models.py --repo <old_repo> --mode <original|v35|an36> --video-dir <raw/utemo> --label-dir <old_repo/testdata/labels> --weights <v35> --head <head> --pair <pair> --threads 8 --out <new_dir/jpeg-MODE.json>` для каждого режима, затем `--compare <new_dir>`. Скрипты `benchmark_ml_three_models.py` и `compare_ml_benchmarks.py` аналогично воспроизводят исторический бенчмарк (параметры как у integrated). При запуске использовать абсолютный путь к скриптам из текущей ветки. Не подменять архивные результаты новыми измерениями.

## 8. Вывод и дальнейшая работа

На известной командной выборке AN36 повысила качество относительно V35, рабочий ML-инференс сохранил сопоставимую вычислительную стоимость. Холодный запуск дольше; реальные потоки имеют пропуски при старте. Дальнейшие шаги: независимая actor-disjoint оценка на данных, не использованных при разработке всей цепочки; расширение примеров Fear/Happy и Surprise/Fear; проверка остальных доменов и регрессий, улучшение детекции отдельно; при необходимости прогрев и отдельная нагрузочная оценка потоков, GPU-валидация. AN36 остаётся экспериментальным режимом. Веса классификаторов включены в репозиторий.
Исходные данные не включаются. Полный набор материалов повторного обучения и независимое подтверждение качества отсутствуют в данном пакете.
