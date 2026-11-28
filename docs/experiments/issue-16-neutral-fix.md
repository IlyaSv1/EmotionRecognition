# Исправление распознавания нейтрального выражения (#16)

## Изменения

На видео `mixkit_neutral_011.mp4` исходная HSEmotion (`enet_b2_7`) преимущественно предсказывала `sad` и `angry` вместо `neutral`. Для проверки исправления используется экспериментальный вариант V35: замороженный backbone EfficientNet-B2, линейный классификатор V33.1, обученный на KDEF, UTeMo и CREMA-D, и фиксированная добавка +0,375 к логиту `neutral` перед softmax. Поправка не является порогом confidence и не меняет веса backbone. Порядок семи классов, предобработка и контракт `predict(faces_bgr)` сохранены. Код проверяет SHA-256 классификатора, форму и значения массивов, порядок классов и отпечаток backbone.

Исходная модель остаётся режимом по умолчанию. V35 доступна только при явном включении и наличии проверенного файла классификатора `models/v35/epoch_11.npz`, добавленного в PR #35. Исходные датасеты и веса backbone HSEmotion в этот PR не включены. Происхождение классификатора и условия использования описаны в [документации ML-модуля](../ml.md). Для активации на общем стенде требуется согласование с ответственными за интеграцию (#24, #25).

## Результат повторного прогона

27.11.2026, локальное окружение Windows x64, Python 3.13.1, CPU. Использован файловый сценарий `app.video_demo`, одинаковые входные видео и настройки анализа. На целевом ролике получено 33 кадра с одним обнаружением лица на кадр для обоих режимов.

| Предсказание | Original | V33.1 без поправки | V35 |
|---|---:|---:|---:|
| neutral | 2 | 11 | 26 |
| sad | 25 | 12 | 4 |
| angry | 6 | 10 | 3 |
| Всего | 33 | 33 | 33 |

Доля neutral выросла с 2/33 (6,06%) до 26/33 (78,79%); число предсказаний sad и angry уменьшилось с 31 до 7. Это функциональная проверка целевого сценария, а не оценка accuracy по независимой разметке.

Повторный прогон всех 16 видео Mixkit завершился успешно для Original и V35. Суммарно получено по 296 обнаружений лиц; в шести роликах оба режима не обнаружили лиц. Число анализируемых кадров и обнаружений по каждому видео совпало; это не подтверждает совпадение всех координат рамок. На `mixkit_dark_neutral_004` число neutral выросло с 8 до 9 из 10. На `mixkit_fear_006` число fear снизилось с 8 до 5 из 8, на `mixkit_sad_012` число sad снизилось с 31 до 29 из 37. На `mixkit_surprise_014` число surprise выросло с 1 до 7 из 12. Названия файлов служат лишь ориентиром, не эталонной покадровой разметкой. Улучшение на всех эмоциях не подтверждено.

## Воспроизведение (PowerShell)

Команды выполняются из корня репозитория с активным Python-окружением и установленными зависимостями. Для V35 используется поставляемый с репозиторием файл классификатора V33.1 `models/v35/epoch_11.npz`. SHA-256: `5df377edda8c3056b225411261a7cbf601bc27e92c4e682b4dbdd26a893e84c2`. Команды ниже проверяют наличие файла и его контрольную сумму перед запуском. Если исходные MP4 отсутствуют в рабочей копии, подготовьте их по [описанию тестовых данных](../../testdata/README.md) либо укажите существующий каталог с этими видео.

```powershell
$head = (Resolve-Path -LiteralPath ".\models\v35\epoch_11.npz" -ErrorAction Stop).Path
if ((Get-FileHash -LiteralPath $head -Algorithm SHA256).Hash -ne '5df377edda8c3056b225411261a7cbf601bc27e92c4e682b4dbdd26a893e84c2') {
    throw "Unexpected classifier SHA-256"
}
$sourceDir = ".\testdata\raw\mixkit"
$videos = @(Get-ChildItem -LiteralPath $sourceDir -Filter '*.mp4' -File -ErrorAction Stop | Sort-Object Name)
if ($videos.Count -ne 16 -or 'mixkit_neutral_011.mp4' -notin $videos.Name) {
    throw "Expected the 16 Mixkit videos including mixkit_neutral_011.mp4"
}
$out = Join-Path '.runtime' ('issue16_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path "$out\original", "$out\v35" -ErrorAction Stop | Out-Null
try {
    foreach ($mode in @('original', 'v35')) {
        Remove-Item Env:EMOTION_ML_V33_WEIGHTS -ErrorAction SilentlyContinue
        Remove-Item Env:EMOTION_ML_V35 -ErrorAction SilentlyContinue
        if ($mode -eq 'v35') {
            $env:EMOTION_ML_V33_WEIGHTS = $head
            $env:EMOTION_ML_V35 = '1'
        }
        foreach ($video in $videos) {
            python -m app.video_demo $video.FullName (Join-Path "$out\$mode" $video.Name)
            if ($LASTEXITCODE -ne 0) { throw "Video analysis failed: $mode / $($video.Name)" }
        }
        $result = Get-Content (Join-Path "$out\$mode" 'mixkit_neutral_011.json') -Raw -Encoding UTF8 | ConvertFrom-Json
        Write-Host "$mode - emotion counts"
        $result.frames | ForEach-Object { $_.faces } | Group-Object emotion | Select-Object Name, Count
    }
} finally {
    Remove-Item Env:EMOTION_ML_V33_WEIGHTS -ErrorAction SilentlyContinue
    Remove-Item Env:EMOTION_ML_V35 -ErrorAction SilentlyContinue
}
```

MP4 и JSON сохраняются в отдельных каталогах `.runtime/issue16_*/original` и `.runtime/issue16_*/v35`. Для запуска V35 через приложение установите те же две переменные окружения до запуска процесса. Для возврата к Original удалите обе переменные и перезапустите приложение. Отсутствующий или несовместимый файл при включённом V35 вызывает ошибку, а не неявный возврат к Original.

## Автоматические тесты

```powershell
python -m pytest tests/test_ml.py tests/test_ml_v33.py -q
```

27.11.2026: 22 теста пройдены (7 исходных и 15 новых). Новые тесты используют синтетический классификатор, не требуют скачивания весов и проверяют порядок результатов, confidence, калибровку, неизменность кешированного bias, возврат к исходному режиму и отклонение некорректных весов/настроек. Фактический прогон V35 с реальными весами проверяется отдельно описанным выше файловым сценарием.

## Ограничения

- Mixkit использован для диагностики и функциональной проверки; повторный прогон не является независимым тестом качества. Confidence и доля neutral не равны accuracy.
- Поправка может увеличивать число ложных neutral на эмоциональных кадрах. Универсальное улучшение, точность 95–98% и поддержка 20 потоков не подтверждены.
- Полные метрики на размеченных данных, анализ #15, измерения скорости и ресурсов и исследование качества входа относятся к #26.
- Включение на общем стенде и распространение весов остаются отдельными условиями; без активации работает Original, и исправление на целевом видео не применяется.
