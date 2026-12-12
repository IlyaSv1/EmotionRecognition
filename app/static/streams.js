(() => {
  const form = document.querySelector('#stream-form');
  const list = document.querySelector('#stream-list');
  const empty = document.querySelector('#stream-empty');
  const listError = document.querySelector('#stream-list-error');
  const formError = document.querySelector('#stream-form-error');
  const template = document.querySelector('#stream-card');
  const formSuccess = document.querySelector('#stream-form-success');
  const submitButton = document.querySelector('#stream-submit');
  const bulk = document.querySelector('#stream-bulk');
  const count = document.querySelector('#stream-count');
  const actionLabels = {start: 'Запустить', stop: 'Остановить', delete: 'Удалить'};
  const cards = new Map();
  const previewRetryDelay = 2000;
  const states = {
    stopped: 'Остановлен', starting: 'Подключение', running: 'Работает',
    reconnecting: 'Переподключение', stopping: 'Остановка', failed: 'Ошибка',
  };
  const allowedActions = {
    stopped: ['start', 'delete'], starting: ['stop'], running: ['stop'],
    reconnecting: ['stop'], stopping: [], failed: ['start', 'stop', 'delete'],
  };
  const statusStyles = {running: 'done', failed: 'error', reconnecting: 'warning'};
  let listRequest;
  let refreshPending = false;
  let generation = 0;
  let timer;
  let bulkBusy = false;

  function message(element, value) {
    element.textContent = value;
    element.hidden = !value;
  }

  async function request(url, options) {
    const response = await fetch(url, options);
    if (response.ok) return response;

    const detail = (await response.json().catch(() => null))?.detail;
    const error = new Error(detail?.message || detail?.[0]?.msg || `Ошибка HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }

  function json(method, body) {
    return {method, headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)};
  }

  function clearPreview(card) {
    if (card.imageUrl) URL.revokeObjectURL(card.imageUrl);
    card.imageUrl = null;
    card.imageKey = null;
    card.image.removeAttribute('src');
    card.image.hidden = true;
    card.placeholder.hidden = false;
  }

  function showCardMessages(card) {
    message(card.error, [card.source.error?.message, card.actionError, card.previewError].filter(Boolean).join(' '));
    message(card.previewNote, card.imageKey && (card.imageKey !== card.frameKey || card.source.stale)
      ? 'Показано устаревшее превью.' : '');
  }

  async function loadPreview(card) {
    const key = card.frameKey;
    if (document.hidden || !card.visible || !key || card.imageKey === key || card.previewRequest) return;
    if (performance.now() < card.previewRetryAt) return;

    const controller = new AbortController();
    card.previewRequest = controller;
    try {
      const response = await request(card.source.latest_result.preview_url, {signal: controller.signal});
      const blob = await response.blob();
      if (controller.signal.aborted || key !== card.frameKey) return;
      if (card.imageUrl) URL.revokeObjectURL(card.imageUrl);
      card.imageUrl = URL.createObjectURL(blob);
      card.imageKey = key;
      card.image.src = card.imageUrl;
      card.image.hidden = false;
      card.placeholder.hidden = true;
      card.previewError = '';
      showCardMessages(card);
    } catch (error) {
      if (!controller.signal.aborted && key === card.frameKey) {
        card.previewRetryAt = performance.now() + previewRetryDelay;
        if (error.status === 409) {
          card.placeholder.textContent = 'Ожидаем доступный кадр';
        } else {
          card.previewError = `Не удалось обновить превью. ${error.message}`;
          card.placeholder.textContent = 'Превью недоступно';
          showCardMessages(card);
        }
      }
    } finally {
      card.previewRequest = null;
      if (card.frameKey !== key || controller.signal.aborted) loadPreview(card);
    }
  }

  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      const card = cards.get(entry.target.dataset.id);
      if (!card) continue;
      card.visible = entry.isIntersecting;
      if (card.visible) loadPreview(card);
      else card.previewRequest?.abort();
    }
  });

  function draw(card, source) {
    card.source = source;
    card.title.textContent = source.name;
    card.status.textContent = states[source.state];
    card.status.className = `result-status ${statusStyles[source.state] || 'waiting'}`;
    const result = source.latest_result;
    const key = result ? `${result.run_id}/${result.sequence}` : null;
    if (key !== card.frameKey) {
      card.frameKey = key;
      card.previewRetryAt = 0;
      card.previewError = '';
      if (!result || !card.imageKey?.startsWith(`${result.run_id}/`)) clearPreview(card);
      card.placeholder.textContent = result ? 'Загружаем кадр…' : 'Ожидаем кадр';
      const emotions = (result?.faces || []).map((face, index) => {
        const item = document.createElement('li');
        item.className = 'emotion-chip';
        item.textContent = `Лицо ${index + 1} · ${emotionLabels[face.emotion] || face.emotion} · ${Math.round(face.confidence * 100)}%`;
        return item;
      });
      card.emotions.replaceChildren(...emotions);
      card.emotions.hidden = !emotions.length;
    }
    card.metrics.textContent = result
      ? `Обнаружений лиц на кадре: ${result.faces.length} · ${source.stale ? 'Устаревший кадр · ' : ''}` +
        `Возраст результата: ${source.result_age_ms} мс · Задержка обработки: ${Math.round(result.processing_latency_ms)} мс`
      : `Обработано кадров: ${source.stats.processed_frames}`;
    showCardMessages(card);
    for (const button of card.buttons) {
      button.disabled = card.busy || !allowedActions[source.state]?.includes(button.dataset.action);
    }
    loadPreview(card);
  }

  function removeCard(id) {
    const card = cards.get(id);
    if (!card) return;
    cards.delete(id);
    card.visible = false;
    card.previewRequest?.abort();
    clearPreview(card);
    observer.unobserve(card.element);
    card.element.remove();
  }

  async function act(card, action) {
    if (action === 'delete' && !confirm(`Удалить источник «${card.source.name}»?`)) return;
    const id = card.source.source_id;
    card.busy = true;
    card.actionError = '';
    draw(card, card.source);
    try {
      const path = `/api/sources/${id}`;
      const response = await request(action === 'delete' ? path : `${path}/${action}`, {
        method: action === 'delete' ? 'DELETE' : 'POST',
      });
      if (action === 'delete') removeCard(id);
      else card.source = await response.json();
    } catch (error) {
      card.actionError = error.message;
    } finally {
      generation++;
      card.busy = false;
      if (cards.has(id)) draw(card, card.source);
      refresh();
    }
  }

  function showSources(sources) {
    const ids = new Set(sources.map(source => source.source_id));
    for (const id of cards.keys()) {
      if (!ids.has(id)) removeCard(id);
    }
    for (const source of sources) {
      const id = source.source_id;
      let card = cards.get(id);
      if (!card) {
        const element = template.content.firstElementChild.cloneNode(true);
        element.dataset.id = id;
        card = {
          element, title: element.querySelector('h3'), status: element.querySelector('.result-status'),
          image: element.querySelector('img'), placeholder: element.querySelector('.stream-preview span'),
          metrics: element.querySelector('.stream-metrics'), error: element.querySelector('.stream-error'),
          emotions: element.querySelector('.stream-emotions'), previewNote: element.querySelector('.stream-preview-note'),
          buttons: element.querySelectorAll('button'), frameKey: null, busy: false,
        };
        for (const button of card.buttons) {
          button.addEventListener('click', () => act(card, button.dataset.action));
        }
        cards.set(id, card);
        list.append(element);
        observer.observe(element);
      }
      if (!card.busy) draw(card, source);
    }
    message(empty, sources.length ? '' : 'Источников пока нет. Добавьте MP4-файл или RTSP-камеру в форме выше.');
    count.textContent = `(${sources.length})`;
    count.hidden = !sources.length;
    bulk.hidden = !sources.length;
    updateBulk();
  }

  function updateBulk() {
    for (const button of bulk.querySelectorAll('button')) {
      const action = button.dataset.bulk;
      button.disabled = bulkBusy || ![...cards.values()].some(
        (card) => !card.busy && allowedActions[card.source.state]?.includes(action));
    }
  }

  async function actAll(action) {
    bulkBusy = true;
    updateBulk();
    const targets = [...cards.values()].filter(
      (card) => !card.busy && allowedActions[card.source.state]?.includes(action));
    for (const card of targets) {
      if (cards.has(card.source.source_id)) await act(card, action);
    }
    bulkBusy = false;
    updateBulk();
    message(listError, targets.some((card) => card.actionError)
      ? `Не для всех источников удалось выполнить «${actionLabels[action]}». Подробности — на карточках.` : '');
  }

  for (const button of bulk.querySelectorAll('button')) {
    button.addEventListener('click', () => actAll(button.dataset.bulk));
  }

  async function refresh() {
    clearTimeout(timer);
    if (document.hidden) return;
    if (listRequest) {
      refreshPending = true;
      return;
    }
    const version = generation;
    const controller = new AbortController();
    listRequest = controller;
    try {
      const response = await request('/api/sources', {signal: controller.signal, cache: 'no-store'});
      const {items} = await response.json();
      if (!controller.signal.aborted && version === generation) {
        showSources(items);
        message(listError, '');
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        message(listError, `Не удалось обновить список. ${error.message}`);
        empty.hidden = true;
      }
    } finally {
      listRequest = null;
      const delay = refreshPending ? 0 : 1000;
      refreshPending = false;
      if (!document.hidden) timer = setTimeout(refresh, delay);
    }
  }

  function updateInput() {
    const isVideo = form.elements.kind.value === 'video';
    for (const [name, active] of [['file', isVideo], ['url', !isVideo]]) {
      const input = form.elements.namedItem(name);
      input.disabled = !active;
      input.required = active;
      input.parentElement.hidden = !active;
    }
  }

  form.elements.kind.addEventListener('change', updateInput);
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    const submit = event.submitter;
    if (submit.disabled) return;
    const data = new FormData(form);
    const payload = {name: data.get('name').trim(), kind: data.get('kind')};
    if (!payload.name) {
      message(formError, 'Введите название источника.');
      return;
    }
    submit.disabled = true;
    submitButton.textContent = payload.kind === 'video' ? 'Загружаем файл…' : 'Добавляем…';
    message(formError, '');
    message(formSuccess, '');
    try {
      if (payload.kind === 'video') {
        const upload = new FormData();
        upload.append('file', data.get('file'));
        const response = await request('/api/videos', {method: 'POST', body: upload});
        payload.video_id = (await response.json()).video_id;
      } else {
        payload.url = data.get('url').trim();
      }
      await request('/api/sources', json('POST', payload));
      form.reset();
      updateInput();
      message(formSuccess, `Источник «${payload.name}» добавлен. Нажмите «Запустить» на его карточке.`);
      generation++;
      refresh();
    } catch (error) {
      message(formError, error.message);
    } finally {
      submit.disabled = false;
      submitButton.textContent = 'Добавить источник';
    }
  });

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      clearTimeout(timer);
      listRequest?.abort();
      for (const card of cards.values()) card.previewRequest?.abort();
    } else {
      refresh();
    }
  });
  updateInput();
  refresh();
})();
