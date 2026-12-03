# Воспроизведение GPU-проверок на Windows

Эти помощники использованы в [Windows-проверке от 03.12.2026](../docs/mvp-test-results/windows-gpu-20261203/WINDOWS_REPORT.md).
Они запускают настоящий API, YuNet и Original EmotiEffLib. Только проверка faults
явно подменяет predict исключением для проверки освобождения ресурсов.

## Установка

Из корня проекта, Python 3.13 x64, совместимый драйвер NVIDIA:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\windows_handoff\setup.ps1
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
$env:EMOTION_DEVICE = 'cuda'
& $python -m pip check
& $python -m pytest
& $python -m windows_handoff.validate preflight
```

Скрипт установки создаёт локальную .venv, устанавливает CUDA 12.6-сборки
PyTorch 2.14.1 / torchvision 0.29.1, зависимости проекта и psutil для мониторинга.
Официальный источник команд: https://pytorch.org/get-started/previous-versions/ .
Параметр ExecutionPolicy относится только к текущему процессу PowerShell.
Предварительно прочитайте скрипт; при существующем окружении установка может
изменить его версии PyTorch. Для сравнения используйте отдельное окружение.

Кэши находятся внутри проекта. Оригинальные веса скачиваются отдельно;
SHA-256 проверяется в validate.weights(). Переопределён только путь к тем же весам,
модель и предсказания не подменены. HOME/USERPROFILE не меняются.
preflight проверяет настоящее вычисление CUDA и настоящий predict на лице из MP4.
Он должен завершиться до нагрузочного прогона, чтобы не держать вторую модель в VRAM.

## Контроль для Олега

Сначала зафиксировать коммит PR, hardware/driver, версии и согласованный профиль.
Запускать последовательно на свободном компьютере, один кейс — новый сервер и
новая папка результатов. Помощник сам выбирает свободный localhost-порт.

```powershell
$out = Join-Path (Get-Location) ('.runtime\gpu-control-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Force $out | Out-Null
& $python -m windows_handoff.validate preflight --output "$out\preflight.json"
# Штатный смешанный профиль: 10 с лицом, 10 без лиц.
& $python -m windows_handoff.validate bench --batch 8 --detector 640 --fps 3 --output "$out\mixed"
# Отдельный профиль с лицами на всех 20 источниках.
& $python -m windows_handoff.validate bench --batch 8 --detector 640 --fps 3 --all-faces --duration 120 --output "$out\all-faces"
# Обычный целевой темп, с сохранением неокруглённых FPS.
& $python -m windows_handoff.validate bench --batch 8 --detector 640 --fps 2 --all-faces --output "$out\target2"
```

За пределами этих аргументов bench использует count 20, duration 60, interval 1,
threads 1, cleanup 60, прогрев модели одним лицом, затем --warmup-timeout60 для
каждого из 20 источников. Внутри вызывается штатный `scripts.source_load` отдельным
процессом. Сохраняются команды/env, логи, исходные metrics.csv/json,
ресурсы и пустота API после очистки. Утилита завершает только собственные процессы.
100% CPU соответствует одному логическому процессору; RSS может повторно учитывать
общие страницы, GPU/VRAM относятся ко всей GPU0. Другую GPU выбирайте явно вместе
с соответствующим изменением мониторинга; данный профиль проверен на одной GPU.

FPS считается отдельно для каждого source_id по разности счётчиков между первым
и последним опросом. Код CLI 0 и состояние running не заменяют эту проверку.
Режим stream_fps3 обеспечивает запас в измеренном профиле, но не гарантирует 3 FPS.
Случаи с заменой выбранных кадров не объявляются беспотерьными.

## Полная последовательность фаз

Для свежего каталога результатов (существующие кейсы не перезаписываются):

```powershell
$out = Join-Path (Get-Location) ('.runtime\windows-validation-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Force $out | Out-Null
New-Item -ItemType Directory -Force .runtime | Out-Null
[IO.File]::WriteAllText((Join-Path (Get-Location) '.runtime\validation-output.txt'), $out, [Text.UTF8Encoding]::new($false))
& $python -m windows_handoff.run_validation tests
& $python -m windows_handoff.run_validation benchmarks
& $python -m windows_handoff.run_validation confirmation
& $python -m windows_handoff.summarize
```

Фаза tests останавливается при ошибке; фазы нагрузочных прогонов сохраняют коды
каждого кейса, итоговый код обёртки сам по себе не подтверждает успех всех кейсов.
В delayed-cold CLI 1 ожидается из-за отсутствия кадров в первых 12 секундах;
проверяйте отдельно успешные stop/delete и пустой реестр. Для остальных кейсов
ненулевой код нужно разобрать. Не запускайте pytest одновременно с измерением FPS.

File, quality и faults запускаются отдельно; файлы и потоки используют настоящую модель:

```powershell
& $python -m windows_handoff.regressions file --output "$out\file"
& $python -m windows_handoff.regressions quality --output "$out\quality"
& $python -m windows_handoff.regressions faults --output "$out\faults"
```

Локальный RTSP проверяется командой `python -m windows_handoff.regressions rtsp --output <новый каталог>`.
Дополнительно нужен `ffmpeg` в PATH и MediaMTX 1.22.1 Windows amd64 по пути
`.cache\mediamtx\mediamtx.exe` из [официального релиза](https://github.com/bluenviron/mediamtx/releases/tag/v1.22.1).
Используется только localhost/TCP; физическую камеру и RTSPS/TLS этот тест не заменяет.
Скачать внешние инструменты нужно отдельно: setup.ps1 их не устанавливает.
Фаза `run_validation regressions` запускает в том числе этот RTSP-кейс, поэтому
до неё проверьте наличие обоих инструментов.

## Ограничения помощников

Записанный commit и версии относятся к конкретному контрольному повтору.
Входной набор из архива проверялся до Git-коммита; не приписывайте ему SHA будущего PR.
Сохранённые скрипты отражают воспроизведённые кейсы; отсутствие ошибок в коротком
прогоне не гарантирует длительную работу на произвольных камерах.
