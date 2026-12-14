"""Testy integracyjne API FastAPI: walidacja wejścia, obsługa błędów i predykcja."""
from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.inference import MAX_FILE_SIZE_BYTES, PROJECT_DIR
from app.main import app


@pytest.fixture(scope='module')
def client():
    with TestClient(app) as test_client:
        yield test_client


def _make_image_bytes(mode: str = 'RGB', size: tuple[int, int] = (256, 256), fmt: str = 'PNG') -> bytes:
    img = Image.new(mode, size, color=120 if mode == 'L' else (40, 120, 180) if mode == 'RGB' else (40, 120, 180, 200))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_health_and_model_info(client: TestClient):
    res = client.get('/api/health')
    assert res.status_code == 200
    body = res.json()
    assert body['status'] == 'ok'
    assert body['model_loaded'] is True
    assert body['model_name'] == 'EfficientNetV2-B0'
    assert body['runtime'] == 'ONNX Runtime'

    info = client.get('/api/model-info')
    assert info.status_code == 200
    info_body = info.json()
    assert info_body['img_size'] == 224
    assert info_body['classes'] == ['penguin', 'turtle']
    assert info_body['onnx_verification']['agreement_numpy_preproc'] == 1.0


def test_predict_valid_real_jpg(client: TestClient):
    sample_path = next((PROJECT_DIR / 'dane' / 'test' / 'penguin').glob('*.jpg'))
    with open(sample_path, 'rb') as f:
        res = client.post(
            '/api/predict',
            files={'file': (sample_path.name, f, 'image/jpeg')},
            data={'include_gradcam': 'false'},
        )
    assert res.status_code == 200
    data = res.json()
    assert data['predicted_class'] in {'penguin', 'turtle'}
    assert abs(data['probabilities']['penguin'] + data['probabilities']['turtle'] - 1.0) < 1e-6
    assert data['inference_time_ms'] >= 0.0
    assert data['gradcam_overlay'] is None


def test_predict_rgba_and_grayscale_png(client: TestClient):
    for mode in ('RGBA', 'L'):
        raw = _make_image_bytes(mode=mode, size=(300, 220), fmt='PNG')
        res = client.post(
            '/api/predict',
            files={'file': (f'sample_{mode}.png', raw, 'image/png')},
            data={'include_gradcam': 'false'},
        )
        assert res.status_code == 200
        data = res.json()
        assert data['image_info']['original_mode'] == mode
        assert data['image_info']['model_input_size'] == '224×224'


def test_predict_with_gradcam(client: TestClient):
    sample_path = next((PROJECT_DIR / 'dane' / 'test' / 'turtle').glob('*.jpg'))
    with open(sample_path, 'rb') as f:
        res = client.post(
            '/api/predict',
            files={'file': (sample_path.name, f, 'image/jpeg')},
            data={'include_gradcam': 'true'},
        )
    assert res.status_code == 200
    data = res.json()
    assert data['gradcam_overlay'] is not None
    assert data['gradcam_overlay'].startswith('data:image/png;base64,')
    assert data['gradcam_time_ms'] >= 0.0


def test_reject_invalid_extension(client: TestClient):
    res = client.post(
        '/api/predict',
        files={'file': ('notes.txt', b'to nie jest obraz', 'text/plain')},
    )
    assert res.status_code == 415
    assert 'detail' in res.json()


def test_reject_corrupted_jpg(client: TestClient):
    res = client.post(
        '/api/predict',
        files={'file': ('fake.jpg', b'not-really-a-jpeg-file', 'image/jpeg')},
    )
    assert res.status_code == 400
    assert 'detail' in res.json()


def test_reject_empty_file(client: TestClient):
    res = client.post(
        '/api/predict',
        files={'file': ('empty.jpg', b'', 'image/jpeg')},
    )
    assert res.status_code == 400


def test_reject_too_small_image(client: TestClient):
    tiny = _make_image_bytes(mode='RGB', size=(8, 8), fmt='PNG')
    res = client.post(
        '/api/predict',
        files={'file': ('tiny.png', tiny, 'image/png')},
    )
    assert res.status_code == 400


def test_reject_oversized_file(client: TestClient):
    huge = b'\x00' * (MAX_FILE_SIZE_BYTES + 1)
    res = client.post(
        '/api/predict',
        files={'file': ('huge.jpg', huge, 'image/jpeg')},
    )
    assert res.status_code == 413


def test_reject_missing_file(client: TestClient):
    res = client.post('/api/predict')
    assert res.status_code == 422


def test_serves_built_react_frontend(client: TestClient):
    res = client.get('/')
    assert res.status_code == 200
    assert 'text/html' in res.headers['content-type']
    assert '<div id="root"></div>' in res.text

