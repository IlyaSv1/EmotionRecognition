const $ = (selector) => document.querySelector(selector);

const elements = {
  input: $("#file-input"),
  mediaOptions: [...document.querySelectorAll(".media-option")],
  sourceTitle: $("#source-title"),
  dropTitle: $("#drop-title"),
  dropRequirements: $("#drop-requirements"),
  dropzone: $("#dropzone"),
  fileCard: $("#file-card"),
  preview: $("#source-preview"),
  audioPreview: $("#source-audio"),
  audioVisual: $("#audio-visual"),
  formatBadge: $("#format-badge"),
  fileName: $("#file-name"),
  fileDetails: $("#file-details"),
  meter: $("#file-meter-value"),
  replace: $("#replace-button"),
  analyze: $("#analyze-button"),
  message: $("#message"),
  empty: $("#empty-result"),
  processing: $("#processing"),
  processingTitle: $("#processing-title"),
  processingCopy: $("#processing-copy"),
  progress: $("#progress-value"),
  progressLabel: $("#progress-label"),
  result: $("#result-content"),
  resultStatus: $("#result-status"),
  resultVideo: $("#result-video"),
  videoDownload: $("#video-download"),
  jsonDownload: $("#json-download"),
  framesCount: $("#frames-count"),
  facesCount: $("#faces-count"),
  analysisFps: $("#analysis-fps"),
  emotionStrip: $("#emotion-strip"),
  newUpload: $("#new-upload-button"),
};

const emotionLabels = {
  neutral: "Нейтрально",
  happy: "Радость",
  sad: "Грусть",
  angry: "Гнев",
  fear: "Страх",
  disgust: "Отвращение",
  surprise: "Удивление",
};

let selectedFile = null;
let activeRun = 0;
let mediaMode = "video";
const mediaSelections = {
  video: null,
  audio: null,
};

const mediaConfig = {
  video: {
    accept: "video/mp4,.mp4",
    title: "Исходное видео",
    dropTitle: "Перетащите видео сюда",
    requirements: "MP4 · H.264 · до 100 МиБ · до 60 секунд",
  },
  audio: {
    accept: "audio/mpeg,audio/wav,audio/mp4,audio/aac,audio/ogg,audio/flac,.mp3,.wav,.m4a,.aac,.ogg,.flac",
    title: "Исходное аудио",
    dropTitle: "Перетащите аудио или музыку сюда",
    requirements: "MP3 · WAV · M4A · AAC · OGG · FLAC · до 100 МиБ",
  },
};

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return "—";
  const units = ["Б", "КиБ", "МиБ", "ГиБ"];
  let value = bytes;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value.toLocaleString("ru-RU", { maximumFractionDigits: index ? 1 : 0 })} ${units[index]}`;
}

function showMessage(text, type = "error") {
  elements.message.textContent = text;
  elements.message.classList.toggle("is-hidden", !text);
  elements.message.classList.toggle("warning", Boolean(text) && type === "warning");
}

function apiError(payload, fallback) {
  const detail = payload?.detail;
  if (typeof detail === "string") return detail;
  if (detail?.message) return detail.message;
  if (Array.isArray(detail) && detail[0]?.msg) return detail[0].msg;
  return fallback;
}

async function request(url, options, fallback) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Нет соединения с сервером. Проверьте, что приложение запущено.");
  }
  if (!response.ok) {
    let payload = null;
    try { payload = await response.json(); } catch { /* empty response */ }
    throw new Error(apiError(payload, fallback));
  }
  return response;
}

function resetResult() {
  activeRun += 1;
  elements.replace.disabled = false;
  elements.empty.classList.remove("is-hidden");
  elements.processing.classList.add("is-hidden");
  elements.result.classList.add("is-hidden");
  elements.resultStatus.className = "result-status waiting";
  elements.resultStatus.textContent = "Ожидает файл";
  elements.resultVideo.removeAttribute("src");
  elements.resultVideo.load();
  elements.videoDownload.removeAttribute("href");
  elements.jsonDownload.removeAttribute("href");
}

function clearSourceDisplay() {
  selectedFile = null;
  elements.input.value = "";
  elements.preview.removeAttribute("src");
  elements.audioPreview.removeAttribute("src");
  elements.preview.load();
  elements.audioPreview.load();
  elements.fileCard.classList.add("is-hidden");
  elements.dropzone.classList.remove("is-hidden");
  elements.replace.classList.add("is-hidden");
  elements.analyze.disabled = true;
  elements.analyze.querySelector("span").textContent = "Начать анализ";
}

function showSourceSelection(selection) {
  const { file, url } = selection;
  const extension = file.name.toLowerCase().split(".").pop();
  const isAudio = mediaMode === "audio";
  selectedFile = file;
  elements.preview.classList.toggle("is-hidden", isAudio);
  elements.audioPreview.classList.toggle("is-hidden", !isAudio);
  elements.audioVisual.classList.toggle("is-hidden", !isAudio);
  if (isAudio) elements.audioPreview.src = url;
  else elements.preview.src = url;
  elements.formatBadge.textContent = extension.toUpperCase();
  elements.fileName.textContent = file.name;
  elements.fileDetails.textContent = isAudio
    ? `${formatBytes(file.size)} · доступно для прослушивания`
    : `${formatBytes(file.size)} · готово к анализу`;
  elements.meter.style.width = `${Math.max(4, Math.min(100, file.size / (100 * 1024 * 1024) * 100))}%`;
  elements.dropzone.classList.add("is-hidden");
  elements.fileCard.classList.remove("is-hidden");
  elements.replace.classList.remove("is-hidden");
  elements.analyze.disabled = isAudio;
  elements.analyze.querySelector("span").textContent = "Начать анализ";
}

function setMediaMode(mode) {
  if (!mediaConfig[mode] || mode === mediaMode) return;
  mediaMode = mode;
  const config = mediaConfig[mode];
  for (const option of elements.mediaOptions) {
    const active = option.dataset.mode === mode;
    option.classList.toggle("active", active);
    option.setAttribute("aria-pressed", String(active));
  }
  elements.input.accept = config.accept;
  elements.sourceTitle.textContent = config.title;
  elements.dropTitle.textContent = config.dropTitle;
  elements.dropRequirements.textContent = config.requirements;
  elements.input.value = "";
  resetResult();
  showMessage("");
  const selection = mediaSelections[mode];
  if (selection) showSourceSelection(selection);
  else clearSourceDisplay();
  if (mode === "audio") {
    showMessage(selection
      ? "Аудио выбрано. Распознавание станет доступно после подключения аудиомодели к backend."
      : "Аудиофайл можно выбрать и прослушать. Для распознавания эмоций требуется подключение отдельной аудиомодели к backend.");
  }
}

function selectFile(file) {
  showMessage("");
  if (!file) return;
  const extension = file.name.toLowerCase().split(".").pop();
  const validVideo = extension === "mp4" || file.type === "video/mp4";
  const validAudio = ["mp3", "wav", "m4a", "aac", "ogg", "flac"].includes(extension) || file.type.startsWith("audio/");
  if (mediaMode === "video" && !validVideo) {
    showMessage("Выберите видео в формате MP4.");
    return;
  }
  if (mediaMode === "audio" && !validAudio) {
    showMessage("Выберите аудиофайл MP3, WAV, M4A, AAC, OGG или FLAC.");
    return;
  }
  if (file.size === 0) {
    showMessage("Выбранный файл пуст.");
    return;
  }
  if (file.size > 100 * 1024 * 1024) {
    showMessage("Размер файла превышает допустимые 100 МиБ.");
    return;
  }

  const previousSelection = mediaSelections[mediaMode];
  if (previousSelection) URL.revokeObjectURL(previousSelection.url);
  const selection = { file, url: URL.createObjectURL(file) };
  mediaSelections[mediaMode] = selection;
  showSourceSelection(selection);
  resetResult();
  if (mediaMode === "audio") showMessage("Аудио выбрано. Распознавание станет доступно после подключения аудиомодели к backend.");
}

function openPicker() {
  if (elements.replace.disabled) return;
  elements.input.click();
}

elements.dropzone.addEventListener("click", openPicker);
elements.replace.addEventListener("click", openPicker);
elements.newUpload.addEventListener("click", openPicker);
elements.input.addEventListener("change", () => selectFile(elements.input.files[0]));
for (const option of elements.mediaOptions) {
  option.addEventListener("click", () => setMediaMode(option.dataset.mode));
}

window.addEventListener("beforeunload", () => {
  for (const selection of Object.values(mediaSelections)) {
    if (selection) URL.revokeObjectURL(selection.url);
  }
});

for (const eventName of ["dragenter", "dragover"]) {
  elements.dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropzone.classList.add("dragging");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  elements.dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropzone.classList.remove("dragging");
  });
}
elements.dropzone.addEventListener("drop", (event) => selectFile(event.dataTransfer.files[0]));

function showProcessing(title, copy) {
  elements.empty.classList.add("is-hidden");
  elements.result.classList.add("is-hidden");
  elements.processing.classList.remove("is-hidden");
  elements.processingTitle.textContent = title;
  elements.processingCopy.textContent = copy;
  elements.resultStatus.className = "result-status processing-state";
  elements.resultStatus.textContent = "В процессе";
}

function setProgress(job) {
  const processed = job.processed_frames || 0;
  elements.progress.classList.add("indeterminate");
  elements.progress.style.removeProperty("width");
  elements.progressLabel.textContent = `${processed} кадров обработано`;
  if (job.status === "queued") {
    elements.processingTitle.textContent = "Задача в очереди";
    elements.processingCopy.textContent = "Анализ начнётся сразу после освобождения обработчика.";
  } else {
    elements.processingTitle.textContent = "Распознаём эмоции";
    elements.processingCopy.textContent = "Анализируем лица и формируем размеченное видео…";
  }
}

function sleep(ms) { return new Promise((resolve) => setTimeout(resolve, ms)); }

function assertActiveRun(runId) {
  if (runId !== activeRun) throw new Error("Анализ отменён.");
}

async function pollJob(jobId, runId) {
  while (runId === activeRun) {
    const response = await request(`/api/jobs/${jobId}`, undefined, "Не удалось получить состояние анализа.");
    assertActiveRun(runId);
    const job = await response.json();
    assertActiveRun(runId);
    setProgress(job);
    if (job.status === "completed") return job;
    if (job.status === "failed") throw new Error(job.error?.message || "Не удалось обработать видео.");
    await sleep(900);
  }
  throw new Error("Анализ отменён.");
}

function renderResult(job, data, isStub = false) {
  const faces = data.frames.reduce((sum, frame) => sum + frame.faces.length, 0);
  const emotionCounts = {};
  for (const frame of data.frames) {
    for (const face of frame.faces) emotionCounts[face.emotion] = (emotionCounts[face.emotion] || 0) + 1;
  }

  elements.processing.classList.add("is-hidden");
  elements.result.classList.remove("is-hidden");
  elements.resultStatus.className = `result-status ${isStub ? "warning" : "done"}`;
  elements.resultStatus.textContent = isStub ? "Режим заглушки" : "Готово";
  elements.resultVideo.src = job.video_url;
  elements.videoDownload.href = job.video_url;
  elements.jsonDownload.href = job.result_url;
  elements.framesCount.textContent = data.frames.length.toLocaleString("ru-RU");
  elements.facesCount.textContent = faces.toLocaleString("ru-RU");
  elements.analysisFps.textContent = `${data.analysis_fps} FPS`;
  elements.emotionStrip.innerHTML = "";

  const entries = Object.entries(emotionCounts).sort((a, b) => b[1] - a[1]);
  if (!entries.length) {
    const chip = document.createElement("div");
    chip.className = "emotion-chip";
    chip.innerHTML = "<b>0</b><span>Лица не найдены</span>";
    elements.emotionStrip.append(chip);
  } else {
    for (const [emotion, count] of entries) {
      const chip = document.createElement("div");
      chip.className = "emotion-chip";
      const countEl = document.createElement("b");
      countEl.textContent = count;
      const label = document.createElement("span");
      label.textContent = emotionLabels[emotion] || emotion;
      chip.append(countEl, label);
      elements.emotionStrip.append(chip);
    }
  }
}

elements.analyze.addEventListener("click", async () => {
  if (!selectedFile) return;
  resetResult();
  const runId = activeRun;
  showMessage("");
  elements.analyze.disabled = true;
  elements.analyze.querySelector("span").textContent = "Анализируем…";
  elements.replace.disabled = true;
  showProcessing("Загружаем видео", "Безопасно передаём файл локальному обработчику…");
  elements.progress.classList.add("indeterminate");
  elements.progress.style.removeProperty("width");
  elements.progressLabel.textContent = "Загрузка файла";

  try {
    const formData = new FormData();
    formData.append("file", selectedFile, selectedFile.name);
    const uploadResponse = await request("/api/videos", { method: "POST", body: formData }, "Не удалось загрузить видео.");
    assertActiveRun(runId);
    const { video_id: videoId } = await uploadResponse.json();
    assertActiveRun(runId);
    const jobResponse = await request("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: videoId }),
    }, "Не удалось запустить анализ.");
    assertActiveRun(runId);
    const { job_id: jobId } = await jobResponse.json();
    assertActiveRun(runId);
    const job = await pollJob(jobId, runId);
    assertActiveRun(runId);
    const resultResponse = await request(job.result_url, undefined, "Не удалось загрузить результат.");
    assertActiveRun(runId);
    const data = await resultResponse.json();
    assertActiveRun(runId);
    const isStub = data.analysis_mode === "stub";
    renderResult(job, data, isStub);
    if (isStub) {
      showMessage("Показан демонстрационный результат заглушки. Реальное распознавание эмоций не выполнялось.", "warning");
    }
  } catch (error) {
    if (runId !== activeRun) return;
    elements.processing.classList.add("is-hidden");
    elements.empty.classList.remove("is-hidden");
    elements.resultStatus.className = "result-status error";
    elements.resultStatus.textContent = "Ошибка";
    showMessage(error.message || "Произошла неизвестная ошибка.");
  } finally {
    if (runId === activeRun) {
      elements.analyze.disabled = false;
      elements.analyze.querySelector("span").textContent = "Запустить повторно";
      elements.replace.disabled = false;
    }
  }
});
