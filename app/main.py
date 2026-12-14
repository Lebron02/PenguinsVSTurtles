"""
Backend FastAPI dla aplikacji webowej klasyfikującej obrazy pingwinów i żółwi
(EfficientNetV2-B0 w ONNX Runtime + opcjonalny Grad-CAM + serwowanie frontendu React).

Uruchomienie lokalne (z folderu głównego projektu):
    .venv\\Scripts\\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.inference import EfficientNetInferenceService, ImageValidationError, PROJECT_DIR
from app.schemas import HealthResponse, ModelInfoResponse, PredictionResponse

FRONTEND_DIST_DIR = PROJECT_DIR / 'frontend' / 'dist'

_service: Optional[EfficientNetInferenceService] = None


def get_service() -> EfficientNetInferenceService:
    global _service
    if _service is None:
        _service = EfficientNetInferenceService()
    return _service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Wczytanie wytrenowanego modelu ONNX jednorazowo przy starcie serwera
    get_service()
    yield


app = FastAPI(
    title='Klasyfikator Pingwin vs Żółw (EfficientNetV2-B0)',
    description='Aplikacja webowa i REST API do klasyfikacji obrazów z użyciem ONNX Runtime oraz opcjonalnym Grad-CAM.',
    version='1.0.0',
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        'http://localhost:5173',
        'http://127.0.0.1:5173',
        'http://localhost:8000',
        'http://127.0.0.1:8000',
    ],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)


@app.exception_handler(ImageValidationError)
async def image_validation_exception_handler(_request, exc: ImageValidationError):
    return JSONResponse(status_code=exc.status_code, content={'detail': exc.message})


@app.get('/api/health', response_model=HealthResponse, tags=['System'])
async def health():
    svc = get_service()
    return HealthResponse(
        status='ok',
        model_loaded=True,
        model_name=svc.config.get('model_name', 'EfficientNetV2-B0'),
        runtime='ONNX Runtime',
        providers=svc.providers,
        gradcam_available=svc.gradcam_available,
    )


@app.get('/api/model-info', response_model=ModelInfoResponse, tags=['Model'])
async def model_info():
    svc = get_service()
    cfg = svc.config
    return ModelInfoResponse(
        model_name=cfg['model_name'],
        architecture=cfg['architecture'],
        img_size=cfg['img_size'],
        classes=list(cfg['class_to_idx'].keys()),
        class_labels_pl=cfg['class_labels_pl'],
        positive_class=cfg['positive_class'],
        threshold=cfg['threshold'],
        runtime='ONNX Runtime',
        onnx_file=cfg['onnx_file'],
        metrics=cfg.get('metrics', {}),
        onnx_verification=cfg.get('onnx_verification', {}),
    )


@app.post('/api/predict', response_model=PredictionResponse, tags=['Predykcja'])
async def predict(
    file: UploadFile = File(..., description='Obraz JPG lub PNG do klasyfikacji'),
    include_gradcam: bool = Form(False, description='Czy wygenerować mapę uwagi Grad-CAM'),
):
    svc = get_service()
    raw_bytes = await file.read()
    rgb_image, image_info = svc.validate_and_load_image(
        raw_bytes=raw_bytes,
        filename=file.filename or '',
        content_type=file.content_type or '',
    )
    result = svc.predict_image(rgb_image, image_info, include_gradcam=include_gradcam)
    return PredictionResponse(**result)


# Serwowanie zbudowanego frontendu React (frontend/dist) z pojedynczego serwera FastAPI
if (FRONTEND_DIST_DIR / 'assets').is_dir():
    app.mount('/assets', StaticFiles(directory=FRONTEND_DIST_DIR / 'assets'), name='assets')


@app.get('/', include_in_schema=False)
async def serve_spa_root():
    index_path = FRONTEND_DIST_DIR / 'index.html'
    if index_path.is_file():
        return FileResponse(index_path)
    return JSONResponse(
        {
            'message': 'Frontend React nie został jeszcze zbudowany. Uruchom: cd frontend && npm run build',
            'api_docs': '/docs',
        }
    )


@app.get('/{full_path:path}', include_in_schema=False)
async def serve_spa_fallback(full_path: str):
    if full_path.startswith('api/') or full_path in {'docs', 'redoc', 'openapi.json'}:
        raise HTTPException(status_code=404, detail='Nie znaleziono zasobu.')
    dist_root = FRONTEND_DIST_DIR.resolve()
    candidate = (dist_root / full_path).resolve()
    if candidate.is_relative_to(dist_root) and candidate.is_file():
        return FileResponse(candidate)
    index_path = dist_root / 'index.html'
    if index_path.is_file():
        return FileResponse(index_path)
    raise HTTPException(status_code=404, detail='Nie znaleziono zasobu.')
