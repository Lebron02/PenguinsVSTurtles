"""Test zgodności predykcji aplikacji (ONNX Runtime / FastAPI) z modelem oryginalnym PyTorch."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image
from torchvision import transforms

from app.inference import PROJECT_DIR
from app.main import app
from sniug_projekt import EFFICIENTNET_V2_B0_NAME, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE


class _OriginalOfflineModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_model = timm.create_model(EFFICIENTNET_V2_B0_NAME, pretrained=False, num_classes=1)

    def forward(self, x):
        return self.base_model(x)


def test_api_predictions_match_pytorch_model():
    weights_path = PROJECT_DIR / 'models' / 'efficientnet_v2_b0.pth'
    pt_model = _OriginalOfflineModel()
    pt_model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=True))
    pt_model.eval()

    tfm = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    test_dir = PROJECT_DIR / 'dane' / 'test'
    samples = sorted((test_dir / 'penguin').glob('*.jpg'))[:5] + sorted((test_dir / 'turtle').glob('*.jpg'))[:5]
    assert len(samples) == 10

    with TestClient(app) as client:
        for img_path in samples:
            img = Image.open(img_path).convert('RGB')
            with torch.no_grad():
                pt_logit = float(pt_model(tfm(img).unsqueeze(0)).squeeze().item())
            pt_prob = float(torch.sigmoid(torch.tensor(pt_logit)).item())
            pt_pred = 'turtle' if pt_prob > 0.5 else 'penguin'

            with open(img_path, 'rb') as f:
                res = client.post(
                    '/api/predict',
                    files={'file': (img_path.name, f, 'image/jpeg')},
                    data={'include_gradcam': 'false'},
                )
            assert res.status_code == 200
            api = res.json()

            assert api['predicted_class'] == pt_pred, f'Rozbieżność klasy dla {img_path.name}'
            assert abs(api['probabilities']['turtle'] - pt_prob) < 1e-4, f'Rozbieżność P dla {img_path.name}'
            assert abs(api['logit'] - pt_logit) < 1e-3, f'Rozbieżność logitu dla {img_path.name}'
