"""
Eksport wytrenowanego modelu EfficientNetV2-B0 (PyTorch) do formatu ONNX
oraz pełna weryfikacja zgodności predykcji w ONNX Runtime na zbiorze testowym.

Uruchomienie (z folderu głównego projektu):
    .venv\\Scripts\\python.exe scripts/export_onnx.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torchvision import transforms

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from sniug_projekt import (  # noqa: E402
    CLASS_TO_IDX,
    DATA_DIR,
    EFFICIENTNET_V2_B0_NAME,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    MODELS_DIR,
    RESULTS_DIR,
    folder_samples,
)

WEIGHTS_PATH = MODELS_DIR / 'efficientnet_v2_b0.pth'
ONNX_PATH = MODELS_DIR / 'efficientnet_v2_b0.onnx'
CONFIG_PATH = MODELS_DIR / 'inference_config.json'
METRICS_PATH = RESULTS_DIR / 'porownanie_test.json'
THRESHOLD = 0.5


class ExportableEfficientNetV2B0(nn.Module):
    """Wersja modelu zgodna z kluczami state_dict oraz eksportem ONNX bez pobierania wag z sieci."""

    def __init__(self, exportable: bool = True):
        super().__init__()
        self.base_model = timm.create_model(
            EFFICIENTNET_V2_B0_NAME,
            pretrained=False,
            num_classes=1,
            exportable=exportable,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x)


def eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def preprocess_pil_numpy(image: Image.Image) -> np.ndarray:
    """Identyczny preprocessing bez zależności od PyTorch (dla czystej inferencji ONNX)."""
    rgb = image.convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return np.expand_dims(arr, axis=0).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def load_saved_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    data = json.loads(METRICS_PATH.read_text(encoding='utf-8'))
    run = data.get('runs', {}).get('EfficientNetV2-B0', {})
    val_m = run.get('val_metrics', {})
    test_m = run.get('test_metrics', {})
    return {
        'total_params': run.get('total_params'),
        'n_features': run.get('n_features'),
        'val_accuracy': val_m.get('accuracy'),
        'val_roc_auc': val_m.get('roc_auc'),
        'test_accuracy': test_m.get('accuracy'),
        'test_roc_auc': test_m.get('roc_auc'),
        'test_precision': test_m.get('precision'),
        'test_recall': test_m.get('recall'),
        'test_f1': test_m.get('f1'),
    }


def export_model(model: nn.Module) -> None:
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    # Usuń ewentualne stare pliki external_data przed eksportem
    data_sidecar = Path(f'{ONNX_PATH}.data')
    if data_sidecar.exists():
        data_sidecar.unlink()

    torch.onnx.export(
        model,
        (dummy_input,),
        str(ONNX_PATH),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['logits'],
        dynamic_axes={'input': {0: 'batch_size'}, 'logits': {0: 'batch_size'}},
        dynamo=False,
    )
    print(f'[1/4] Wyeksportowano model do: {ONNX_PATH} ({ONNX_PATH.stat().st_size / (1024 * 1024):.2f} MB)')


def check_onnx_graph() -> None:
    onnx_model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(onnx_model)
    print('[2/4] Walidacja grafu ONNX (onnx.checker.check_model): OK')


def verify_predictions(pt_model: nn.Module) -> dict:
    session = ort.InferenceSession(str(ONNX_PATH), providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    print(f'[3/4] Wczytano model w ONNX Runtime (providers={session.get_providers()}, input={input_name})')

    tfm = eval_transform()
    samples = folder_samples('test')
    if not samples:
        raise RuntimeError(f'Brak próbek w {DATA_DIR / "test"}')

    pt_logits, ort_logits, ort_np_logits, labels = [], [], [], []
    with torch.no_grad():
        for path, label in samples:
            img = Image.open(path).convert('RGB')
            tensor = tfm(img).unsqueeze(0)
            pt_out = float(pt_model(tensor).squeeze().item())

            ort_out = float(session.run(None, {input_name: tensor.numpy()})[0].squeeze())
            np_arr = preprocess_pil_numpy(img)
            ort_np_out = float(session.run(None, {input_name: np_arr})[0].squeeze())

            pt_logits.append(pt_out)
            ort_logits.append(ort_out)
            ort_np_logits.append(ort_np_out)
            labels.append(label)

    pt_logits_arr = np.asarray(pt_logits, dtype=np.float64)
    ort_logits_arr = np.asarray(ort_logits, dtype=np.float64)
    ort_np_logits_arr = np.asarray(ort_np_logits, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)

    pt_probs = sigmoid(pt_logits_arr)
    ort_probs = sigmoid(ort_logits_arr)
    ort_np_probs = sigmoid(ort_np_logits_arr)

    pt_preds = (pt_probs > THRESHOLD).astype(int)
    ort_preds = (ort_probs > THRESHOLD).astype(int)
    ort_np_preds = (ort_np_probs > THRESHOLD).astype(int)

    summary = {
        'num_test_samples': int(len(samples)),
        'max_abs_logit_diff_same_tensor': float(np.max(np.abs(pt_logits_arr - ort_logits_arr))),
        'max_abs_prob_diff_same_tensor': float(np.max(np.abs(pt_probs - ort_probs))),
        'max_abs_prob_diff_numpy_preproc': float(np.max(np.abs(pt_probs - ort_np_probs))),
        'agreement_same_tensor': float(np.mean(pt_preds == ort_preds)),
        'agreement_numpy_preproc': float(np.mean(pt_preds == ort_np_preds)),
        'pytorch_test_accuracy': float(accuracy_score(labels_arr, pt_preds)),
        'onnx_test_accuracy': float(accuracy_score(labels_arr, ort_np_preds)),
        'onnx_test_roc_auc': float(roc_auc_score(labels_arr, ort_np_probs)),
    }

    print('[4/4] Porównanie PyTorch vs ONNX Runtime na zbiorze testowym:')
    print(f"      Próbki: {summary['num_test_samples']}")
    print(f"      Max |Δlogit| (ten sam tensor): {summary['max_abs_logit_diff_same_tensor']:.2e}")
    print(f"      Max |ΔP| (ten sam tensor):     {summary['max_abs_prob_diff_same_tensor']:.2e}")
    print(f"      Max |ΔP| (PIL+NumPy preproc):  {summary['max_abs_prob_diff_numpy_preproc']:.2e}")
    print(f"      Zgodność klas:                 {summary['agreement_numpy_preproc'] * 100:.2f}%")
    print(f"      Test Accuracy (ONNX):          {summary['onnx_test_accuracy'] * 100:.2f}% "
          f"(AUC = {summary['onnx_test_roc_auc']:.4f})")

    if summary['agreement_numpy_preproc'] < 1.0 or summary['max_abs_prob_diff_numpy_preproc'] > 1e-3:
        raise RuntimeError(f'Zbyt duża rozbieżność między PyTorch a ONNX: {summary}')

    return summary


def write_inference_config(verification: dict) -> None:
    idx_to_class = {str(idx): name for name, idx in CLASS_TO_IDX.items()}
    config = {
        'model_name': 'EfficientNetV2-B0',
        'architecture': EFFICIENTNET_V2_B0_NAME,
        'weights_file': 'models/efficientnet_v2_b0.pth',
        'onnx_file': 'models/efficientnet_v2_b0.onnx',
        'onnx_opset': 17,
        'input_name': 'input',
        'output_name': 'logits',
        'img_size': IMG_SIZE,
        'channels': 3,
        'color_mode': 'RGB',
        'resize_interpolation': 'BILINEAR',
        'normalization': {
            'mean': IMAGENET_MEAN,
            'std': IMAGENET_STD,
        },
        'class_to_idx': CLASS_TO_IDX,
        'idx_to_class': idx_to_class,
        'class_labels_pl': {
            'penguin': 'Pingwin',
            'turtle': 'Żółw',
        },
        'positive_class': 'turtle',
        'threshold': THRESHOLD,
        'gradcam_layer': 'base_model.conv_head',
        'metrics': load_saved_metrics(),
        'onnx_verification': verification,
    }
    CONFIG_PATH.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Zapisano konfigurację inferencji: {CONFIG_PATH}')


def main() -> None:
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f'Brak pliku wag: {WEIGHTS_PATH}')

    model = ExportableEfficientNetV2B0(exportable=True)
    state = torch.load(WEIGHTS_PATH, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    export_model(model)
    check_onnx_graph()
    verification = verify_predictions(model)
    write_inference_config(verification)


if __name__ == '__main__':
    main()
