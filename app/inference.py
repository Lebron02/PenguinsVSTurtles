"""
Warstwa inferencyjna dla modelu EfficientNetV2-B0 (ONNX Runtime + opcjonalny Grad-CAM w PyTorch).

Model jest ładowany jednorazowo przy starcie aplikacji z zapisanych wag,
bez ponownego treningu i bez pobierania danych z sieci.
"""
from __future__ import annotations

import base64
import io
import json
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / 'models'
CONFIG_PATH = MODELS_DIR / 'inference_config.json'
ONNX_PATH = MODELS_DIR / 'efficientnet_v2_b0.onnx'
WEIGHTS_PATH = MODELS_DIR / 'efficientnet_v2_b0.pth'

ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
ALLOWED_PIL_FORMATS = {'JPEG', 'PNG'}
ALLOWED_CONTENT_TYPES = {'image/jpeg', 'image/jpg', 'image/png', 'application/octet-stream', ''}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_DIM = 16
LOW_CONFIDENCE_THRESHOLD = 0.65


class ImageValidationError(Exception):
    """Błąd walidacji pliku wejściowego mapowany na kod HTTP."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


class EfficientNetInferenceService:
    """Obsługuje preprocessing, inferencję ONNX Runtime oraz leniwie ładowany Grad-CAM."""

    def __init__(
        self,
        config_path: Path = CONFIG_PATH,
        onnx_path: Path = ONNX_PATH,
        weights_path: Path = WEIGHTS_PATH,
    ):
        if not config_path.exists():
            raise FileNotFoundError(
                f'Brak pliku konfiguracji inferencji: {config_path}. '
                'Uruchom najpierw: python scripts/export_onnx.py'
            )
        if not onnx_path.exists():
            raise FileNotFoundError(
                f'Brak pliku modelu ONNX: {onnx_path}. '
                'Uruchom najpierw: python scripts/export_onnx.py'
            )

        self.config_path = config_path
        self.onnx_path = onnx_path
        self.weights_path = weights_path
        self.config = json.loads(config_path.read_text(encoding='utf-8'))

        self.img_size: int = int(self.config['img_size'])
        self.mean = np.asarray(self.config['normalization']['mean'], dtype=np.float32)
        self.std = np.asarray(self.config['normalization']['std'], dtype=np.float32)
        self.threshold: float = float(self.config.get('threshold', 0.5))
        self.class_labels_pl: dict[str, str] = self.config.get(
            'class_labels_pl', {'penguin': 'Pingwin', 'turtle': 'Żółw'}
        )

        self.session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.providers = self.session.get_providers()

        # Leniwa inicjalizacja PyTorch tylko wtedy, gdy użytkownik poprosi o mapę Grad-CAM
        self._pt_model = None
        self._pt_device = None

    @property
    def gradcam_available(self) -> bool:
        return self.weights_path.exists()

    def validate_and_load_image(
        self,
        raw_bytes: bytes,
        filename: str = '',
        content_type: str = '',
    ) -> tuple[Image.Image, dict]:
        if not raw_bytes:
            raise ImageValidationError(400, 'Przesłany plik jest pusty. Wybierz poprawny obraz JPG lub PNG.')

        if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
            max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
            raise ImageValidationError(
                413,
                f'Plik jest zbyt duży ({len(raw_bytes) / (1024 * 1024):.1f} MB). Maksymalny rozmiar to {max_mb} MB.',
            )

        suffix = Path(filename).suffix.lower() if filename else ''
        if suffix and suffix not in ALLOWED_EXTENSIONS:
            raise ImageValidationError(
                415,
                f'Nieobsługiwane rozszerzenie pliku „{suffix}”. Dozwolone są wyłącznie pliki JPG oraz PNG.',
            )

        if content_type and content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise ImageValidationError(
                415,
                f'Nieobsługiwany typ pliku ({content_type}). Prześlij obraz w formacie JPG lub PNG.',
            )

        # Weryfikacja integralności i faktycznego formatu binarnego (ochrona przed fałszywym rozszerzeniem)
        try:
            with Image.open(io.BytesIO(raw_bytes)) as probe:
                detected_format = (probe.format or '').upper()
                probe.verify()
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise ImageValidationError(
                400,
                'Nie udało się odczytać pliku jako obrazu. Plik może być uszkodzony lub nie jest obrazem JPG/PNG.',
            ) from exc

        if detected_format not in ALLOWED_PIL_FORMATS:
            raise ImageValidationError(
                415,
                f'Wykryto nieobsługiwany format obrazu ({detected_format or "nieznany"}). '
                'Prześlij obraz JPG lub PNG.',
            )

        try:
            image = Image.open(io.BytesIO(raw_bytes))
            image = ImageOps.exif_transpose(image)
            original_width, original_height = image.size
            original_mode = image.mode
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise ImageValidationError(
                400,
                'Obraz jest uszkodzony i nie można wczytać jego pikseli.',
            ) from exc

        if original_width < MIN_IMAGE_DIM or original_height < MIN_IMAGE_DIM:
            raise ImageValidationError(
                400,
                f'Obraz jest zbyt mały ({original_width}×{original_height} px). '
                f'Minimalne wymiary to {MIN_IMAGE_DIM}×{MIN_IMAGE_DIM} px.',
            )

        rgb_image = image.convert('RGB')
        meta = {
            'filename': filename or 'upload.jpg',
            'original_width': int(original_width),
            'original_height': int(original_height),
            'original_mode': str(original_mode),
            'file_size_bytes': int(len(raw_bytes)),
            'model_input_size': f'{self.img_size}×{self.img_size}',
        }
        return rgb_image, meta

    def preprocess(self, rgb_image: Image.Image) -> np.ndarray:
        """Preprocessing 1:1 z procesem ewaluacji w sniug_projekt.py."""
        resized = rgb_image.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        arr = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(arr, axis=0).astype(np.float32)

    def predict_image(
        self,
        rgb_image: Image.Image,
        image_info: dict,
        include_gradcam: bool = False,
    ) -> dict:
        input_tensor = self.preprocess(rgb_image)

        t0 = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: input_tensor})
        inference_ms = (time.perf_counter() - t0) * 1000.0

        logit = float(np.asarray(outputs[0]).squeeze())
        p_turtle = 1.0 / (1.0 + math.exp(-logit))
        p_penguin = 1.0 - p_turtle

        predicted_class = 'turtle' if p_turtle > self.threshold else 'penguin'
        predicted_label = self.class_labels_pl.get(predicted_class, predicted_class)
        confidence = p_turtle if predicted_class == 'turtle' else p_penguin

        gradcam_overlay: Optional[str] = None
        gradcam_time_ms: Optional[float] = None
        gradcam_target_label: Optional[str] = None

        if include_gradcam:
            if not self.gradcam_available:
                raise ImageValidationError(500, 'Brak pliku wag PyTorch wymaganego do obliczenia Grad-CAM.')
            gc_t0 = time.perf_counter()
            gradcam_overlay = self.compute_gradcam_data_url(rgb_image, input_tensor, predicted_class)
            gradcam_time_ms = (time.perf_counter() - gc_t0) * 1000.0
            gradcam_target_label = predicted_label

        return {
            'predicted_class': predicted_class,
            'predicted_label': predicted_label,
            'confidence': float(confidence),
            'probabilities': {
                'penguin': float(p_penguin),
                'turtle': float(p_turtle),
            },
            'logit': logit,
            'threshold': self.threshold,
            'inference_time_ms': round(inference_ms, 2),
            'runtime': 'ONNX Runtime',
            'model_name': self.config.get('model_name', 'EfficientNetV2-B0'),
            'low_confidence_warning': bool(confidence < LOW_CONFIDENCE_THRESHOLD),
            'image_info': image_info,
            'gradcam_overlay': gradcam_overlay,
            'gradcam_time_ms': round(gradcam_time_ms, 2) if gradcam_time_ms is not None else None,
            'gradcam_target_label': gradcam_target_label,
        }

    def _ensure_pytorch_model(self):
        if self._pt_model is not None:
            return self._pt_model, self._pt_device

        import timm
        import torch
        import torch.nn as nn

        class _OfflineEfficientNetV2B0(nn.Module):
            def __init__(self, arch: str):
                super().__init__()
                self.base_model = timm.create_model(arch, pretrained=False, num_classes=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.base_model(x)

        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = _OfflineEfficientNetV2B0(self.config['architecture']).to(dev)
        state = torch.load(self.weights_path, map_location=dev, weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()

        self._pt_model = model
        self._pt_device = dev
        return self._pt_model, self._pt_device

    def compute_gradcam_data_url(
        self,
        rgb_image: Image.Image,
        preprocessed_nchw: np.ndarray,
        predicted_class: str,
    ) -> str:
        """Oblicza mapę ciepła Grad-CAM (LayerGradCam na conv_head) dla przewidzianej klasy."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from captum.attr import LayerGradCam

        model, dev = self._ensure_pytorch_model()

        class _SignedWrapper(nn.Module):
            def __init__(self, inner: nn.Module, sign: float):
                super().__init__()
                self.inner = inner
                self.sign = sign

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.sign * self.inner(x)

        # Dla klasy pozytywnej (turtle) sign=+1, dla klasy negatywnej (penguin) sign=-1,
        # dzięki czemu mapa ciepła zawsze wskazuje obszary wspierające podjętą decyzję.
        sign = 1.0 if predicted_class == 'turtle' else -1.0
        wrapped = _SignedWrapper(model, sign)

        x = torch.from_numpy(preprocessed_nchw).to(dev).requires_grad_(True)
        cam_attr = LayerGradCam(wrapped, model.base_model.conv_head)
        cam = cam_attr.attribute(x, target=0, relu_attributions=True)
        cam = F.interpolate(cam, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        heatmap = cam.squeeze().detach().cpu().numpy().astype(np.float64)
        heatmap = np.maximum(heatmap, 0.0)
        lo, hi = float(heatmap.min()), float(heatmap.max())
        if hi - lo >= 1e-12:
            heatmap = (heatmap - lo) / (hi - lo)
        else:
            heatmap = np.zeros_like(heatmap)

        rgb_resized = np.asarray(
            rgb_image.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR),
            dtype=np.float64,
        ) / 255.0
        colored = plt.get_cmap('jet')(heatmap)[..., :3]
        overlay = np.clip(0.55 * rgb_resized + 0.45 * colored, 0.0, 1.0)
        overlay_uint8 = (overlay * 255).astype(np.uint8)

        buf = io.BytesIO()
        Image.fromarray(overlay_uint8).save(buf, format='PNG')
        b64 = base64.b64encode(buf.getvalue()).decode('ascii')
        return f'data:image/png;base64,{b64}'
