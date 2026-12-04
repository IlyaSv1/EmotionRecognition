import math
import threading
import time
from uuid import uuid4

import cv2
import numpy as np
import pytest
import torch

from app import ml
from app.config import Settings
from app.inference import SerializedPredict
from app.stream_types import StreamConfig
from app.streaming import StreamRuntime, _Source, _Frame
from app.video import FaceDetector


@pytest.fixture
def uncached_model():
    ml._get_model.cache_clear()
    yield
    ml._get_model.cache_clear()


@pytest.mark.parametrize('device', ['cuda', 'mps'])
def test_gpu_weights_are_loaded_through_cpu_then_moved(monkeypatch, uncached_model, device):
    calls = []

    class Network:
        def to(self, target):
            calls.append(('move', target))
            return self

    class Recognizer:
        def __init__(self, **kwargs):
            calls.append(('load', kwargs['device']))
            self.model = Network()

    monkeypatch.setenv('EMOTION_DEVICE', device)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.setattr(ml, 'EmotiEffLibRecognizer', Recognizer)
    model = ml._get_model()
    assert model.device == device
    assert calls == [('load', 'cpu'), ('move', device)]
    assert ml._get_model() is model


@pytest.mark.parametrize('device', ['cuda', 'mps'])
def test_requested_unavailable_gpu_does_not_silently_run_on_cpu(monkeypatch, uncached_model, device):
    monkeypatch.setenv('EMOTION_DEVICE', device)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='unavailable'):
        ml._get_model()


def test_candidate_gpu_is_explicitly_rejected_before_loading_weights(monkeypatch, uncached_model):
    monkeypatch.setenv('EMOTION_DEVICE', 'cuda')
    monkeypatch.setenv(ml.V33_WEIGHTS_ENV, 'candidate.npz')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    with pytest.raises(ValueError, match='V33/V35'):
        ml._get_model()


def test_original_predict_disables_autograd(monkeypatch):
    class Model:
        def predict_emotions(self, images, logits=False):
            assert torch.is_inference_mode_enabled()
            return ['Happiness'], np.array([[0, 0, 0, 1, 0, 0, 0]])
    monkeypatch.setattr(ml, '_get_model', lambda: Model())
    assert ml.predict([np.zeros((20, 20, 3), np.uint8)])[0]['emotion'] == 'happy'


def test_gpu_file_prediction_bounds_batch_size_and_keeps_face_order(monkeypatch):
    batches=[]
    class Model:
        device='cuda'
        def predict_emotions(self, images, logits=False):
            batches.append(len(images))
            return (['Happiness' if int(image[0,0,0])%2==0 else 'Sadness' for image in images],
                    np.full((len(images),1),.9))
    monkeypatch.setattr(ml,'_get_model',lambda:Model())
    result=ml.predict([np.full((20,20,3),i,np.uint8) for i in range(20)])
    assert batches==[8,8,4]
    assert [r['emotion'] for r in result]==['happy' if i%2==0 else 'sad' for i in range(20)]


def test_scaled_detector_restores_boxes_and_uses_original_bgr_crops(monkeypatch):
    class Model:
        def setInputSize(self, size):
            assert size == (64, 32)
        def detect(self, image):
            assert image.shape == (32, 64, 3)
            return 1, np.array([[10.5, 5.25, 20.1, 15.25], [-3, -4, 80, 40]], np.float32)
    monkeypatch.setattr(cv2.FaceDetectorYN, 'create', lambda *args: Model())
    image = np.arange(101*203*3, dtype=np.uint8).reshape((101, 203, 3))
    faces = FaceDetector(max_side=64).detect(image)
    assert faces[0][0] == (math.floor(10.5*203/64), math.floor(5.25*101/32),
                            math.ceil(30.6*203/64), math.ceil(20.5*101/32))
    assert faces[1][0] == (0, 0, 203, 101)
    for (x1,y1,x2,y2), crop in faces:
        np.testing.assert_array_equal(crop, image[y1:y2,x1:x2])
        assert not np.shares_memory(crop, image)


@pytest.mark.parametrize('fps', ['0', '-1', 'nan', 'inf', 'invalid'])
def test_invalid_stream_fps_is_rejected(monkeypatch, fps):
    monkeypatch.setenv('EMOTION_STREAM_FPS', fps)
    with pytest.raises(ValueError):
        Settings()


def test_stream_fps_does_not_change_file_analysis(monkeypatch):
    monkeypatch.setenv('EMOTION_STREAM_FPS', '5')
    settings = Settings()
    assert settings.streaming_fps == 5
    assert settings.analysis_fps == 2


class CompletedThread:
    def join(self, timeout=None): pass
    def is_alive(self): return False


def prepare_ready(runtime, events, count):
    sources = []
    # Все слоты готовы до пробуждения настоящего общего исполнителя.
    with runtime._condition:
        for marker in range(count):
            config = StreamConfig(source_id=uuid4(), run_id=uuid4(), kind='video', uri='unused.mp4')
            source = _Source(config, events.append, thread=CompletedThread())
            now = time.monotonic_ns()
            source.slot = _Frame(np.full((40,40,3), marker, np.uint8), 0, now, time.time_ns(), 0)
            source.stats = source.stats.model_copy(update={'selected_frames':1, 'decoded_frames':1})
            runtime._sources[config.source_id] = source
            runtime._rotation.append(config.source_id)
            sources.append(source)
        runtime._condition.notify_all()
    return sources


def wait(predicate):
    end = time.monotonic()+3
    while time.monotonic()<end:
        if predicate(): return
        time.sleep(0.01)
    raise AssertionError('Condition not reached')


def detect(_, image):
    return [((0,0,20,20), image[:20,:20].copy())]


def test_cross_source_batch_preserves_prediction_mapping(monkeypatch):
    monkeypatch.setenv('EMOTION_STREAM_BATCH', '4')
    monkeypatch.setattr(FaceDetector, 'detect', detect)
    batches = []
    def predict(crops):
        markers = [int(crop[0,0,0]) for crop in crops]
        batches.append(markers)
        return [{'emotion': ['happy','sad','neutral','angry'][m], 'confidence': .8} for m in markers]
    events = []
    runtime = StreamRuntime(SerializedPredict(predict))
    sources = prepare_ready(runtime, events, 4)
    try:
        wait(lambda: len([e for e in events if e.type=='frame'])==4)
        assert batches == [[0,1,2,3]]
        frames = {e.source_id:e for e in events if e.type=='frame'}
        for source, emotion in zip(sources,['happy','sad','neutral','angry']):
            event = frames[source.config.source_id]
            assert event.faces[0].emotion == emotion
            assert event.timings.inference_batch_size == 4
            stages = sum(v for k,v in event.timings.model_dump().items() if k.endswith('_ms'))
            latency = (event.completed_monotonic_ns-event.received_monotonic_ns)/1e6
            assert stages == pytest.approx(latency, abs=.2)
    finally:
        runtime.close()


def test_one_source_batch_error_does_not_stop_other_sources(monkeypatch):
    monkeypatch.setenv('EMOTION_STREAM_BATCH','4')
    monkeypatch.setattr(FaceDetector,'detect',detect)
    def predict(crops):
        if any(crop[0,0,0]==2 for crop in crops): raise RuntimeError('Bad crop')
        return [{'emotion':'happy','confidence':.8} for _ in crops]
    events=[]
    runtime=StreamRuntime(predict)
    sources=prepare_ready(runtime,events,3)
    try:
        wait(lambda: len([e for e in events if e.type=='frame'])==2 and not any(s.busy for s in sources))
        assert sources[2].failure=='INFERENCE_FAILED'
        assert sources[2].stopped.is_set()
        assert all(not s.stopped.is_set() for s in sources[:2])
        assert {e.source_id for e in events if e.type=='frame'} == {s.config.source_id for s in sources[:2]}
    finally:
        runtime.close()


def test_stop_during_shared_batch_waits_and_only_discards_stopped_source(monkeypatch):
    monkeypatch.setenv('EMOTION_STREAM_BATCH','4')
    monkeypatch.setattr(FaceDetector,'detect',detect)
    entered,release=threading.Event(),threading.Event()
    def predict(crops):
        entered.set()
        assert release.wait(3)
        return [{'emotion':'happy','confidence':.8} for _ in crops]
    events=[]
    runtime=StreamRuntime(predict)
    sources=prepare_ready(runtime,events,4)
    try:
        assert entered.wait(3)
        first=sources[0].config
        with pytest.raises(TimeoutError):runtime.stop(first.source_id,first.run_id,timeout=.01)
        assert first.source_id in runtime._sources
        release.set()
        wait(lambda: len([e for e in events if e.type=='frame'])==3 and not any(s.busy for s in sources))
        assert not [e for e in events if e.type=='frame' and e.source_id==first.source_id]
        runtime.stop(first.source_id,first.run_id)
        assert first.source_id not in runtime._sources
        assert all(not s.stopped.is_set() for s in sources[1:])
    finally:
        release.set()
        runtime.close()


def test_large_face_group_is_split_into_bounded_ordered_model_calls():
    batches=[]
    def predict(crops):
        batches.append(len(crops))
        return [{'marker':int(crop[0,0,0])} for crop in crops]
    runtime=StreamRuntime(SerializedPredict(predict))
    try:
        crops=[np.full((2,2,3),i,np.uint8) for i in range(20)]
        predictions,waiting,running,started,completed=runtime._predict_crops(crops)
        assert batches==[8,8,4]
        assert [p['marker'] for p in predictions]==list(range(20))
        assert waiting>=0 and running>=0 and completed>=started
    finally:
        runtime.close()
