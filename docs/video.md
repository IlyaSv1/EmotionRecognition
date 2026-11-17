# Обработка видео

## Самостоятельный запуск

Для проекта нужен Python 3.13. Из корня репозитория на Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m app.video_demo "input.mp4" "annotated.mp4"
```

На macOS и Linux:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest
.venv/bin/python -m app.video_demo "input.mp4" "annotated.mp4"
```

Если окружение у вас уже есть, используйте его Python. Укажите новый выходной файл
в существующем каталоге. Команда запишет `annotated.mp4` и `annotated.json` рядом.

Входной файл должен содержать видео MP4/H.264 длительностью до 60 секунд и размером до 100 МиБ.
Допускаются 2–30 кадров/с и разрешение до 1920×1080, включая портретную ориентацию.
FFmpeg поставляется с `imageio-ffmpeg` на поддерживаемых платформах. Свой исполняемый
файл можно указать через переменную `IMAGEIO_FFMPEG_EXE`.

При первом кадре с лицами EmotiEffLib загружает веса HSEmotion в локальный кеш, если файл
модели ещё отсутствует. См. [документацию ML-модуля](ml.md).

## Ручная проверка

1. Возьмите короткий MP4 с одним или несколькими лицами. Откройте `annotated.mp4` и
   убедитесь, что у обнаруженных лиц есть рамки и подписи на английском.
2. Откройте `annotated.json`. Для каждого выходного кадра проверьте `timestamp_ms` и `faces`.
   У лица есть `bbox` в координатах исходного кадра, `emotion` и `confidence` от 0 до 1.
   При входных 8 кадрах/с ожидаются отметки `0`, `500`, `1000` мс и далее.
   При входных 7 кадрах/с второй выбранный кадр имеет отметку около `571` мс.
3. Повторите на видео без лиц и с другим выходным именем. Кадры остаются в видео и JSON,
   списки `faces` пусты.
4. Передайте повреждённый MP4. Команда должна завершиться с ошибкой. Проверьте, что выходных файлов нет.
5. Если установлен `ffprobe`, проверьте выход командой ниже. Ожидается одна видеодорожка
   `h264`, `yuv420p`, `2/1`. Размеры сохраняются, нечётные стороны дополняются до чётных.

```sh
ffprobe -v error -show_entries stream=codec_type,codec_name,pix_fmt,avg_frame_rate,width,height -of json annotated.mp4
```

## Интерфейс для интеграции

Backend может передать `VideoAnalyzer(predict)` из `app/analysis.py` в
`create_app(analyzer=...)`, где `predict` импортируется из `app.ml`.
Анализатор реализует общий интерфейс `Analyzer`. API уже использует эту связку по умолчанию:
обычный запуск `uvicorn app.main:app` выполняет реальное распознавание.
Заглушка доступна только при явной передаче `StubAnalyzer()` в `create_app`.

Веса [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
и MIT-лицензия находятся в `app/models/`. Классификатор получает исходные вырезки BGR.
Небольшие и частично закрытые лица, лица в профиль и при плохом освещении могут быть пропущены.
При недоступных временных метках время оценивается по номеру кадра и частоте источника.
