"""
SNiUG XAI: Grad-CAM + Integrated Gradients dla EfficientNetV2-B0.

Uruchomienie:
    .venv\\Scripts\\python.exe -u sniug_xai.py

Wyniki: wyniki/xai/ (PNG + xai_meta.json)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, LayerGradCam
from PIL import Image
from torchvision import transforms

import captum
from sniug_projekt import (
    CLASS_TO_IDX,
    DATA_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    MODELS_DIR,
    PROJECT_DIR,
    RESULTS_DIR,
    SEED,
    PenguinTurtleEfficientNetV2B0,
    device,
    set_seed,
)

OUT_DIR = RESULTS_DIR / 'xai'
WEIGHTS_PATH = MODELS_DIR / 'efficientnet_v2_b0.pth'
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}
IG_STEPS = 64
DELETION_STEPS = 10
GRADCAM_LAYER = 'base_model.conv_head'


def eval_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def denormalize(tensor):
    mean = torch.tensor(IMAGENET_MEAN, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=tensor.device).view(3, 1, 1)
    img = (tensor * std + mean).clamp(0, 1)
    return img.detach().cpu().permute(1, 2, 0).numpy()


def load_model():
    model = PenguinTurtleEfficientNetV2B0(freeze_base=False).to(device)
    state = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def load_tensor(path):
    image = Image.open(path).convert('RGB')
    tensor = eval_transform()(image).unsqueeze(0).to(device)
    return tensor, np.asarray(image.resize((IMG_SIZE, IMG_SIZE)))


@torch.no_grad()
def predict(model, x):
    logit = model(x).squeeze().item()
    prob = torch.sigmoid(torch.tensor(logit)).item()
    pred = int(prob > 0.5)
    return {
        'logit': float(logit),
        'p_turtle': float(prob),
        'pred_idx': pred,
        'pred': IDX_TO_CLASS[pred],
    }


def normalize_map(arr):
    arr = np.asarray(arr, dtype=np.float64)
    arr = np.maximum(arr, 0)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def overlay_heatmap(rgb, heatmap, alpha=0.45):
    cmap = plt.get_cmap('jet')
    colored = cmap(heatmap)[..., :3]
    return np.clip((1 - alpha) * rgb.astype(np.float64) / 255.0 + alpha * colored, 0, 1)


def compute_gradcam(model, x):
    layer = model.base_model.conv_head
    cam_attr = LayerGradCam(model, layer)
    cam = cam_attr.attribute(x, target=0, relu_attributions=True)
    cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)
    return normalize_map(cam.squeeze().detach().cpu().numpy())


def compute_ig(model, x):
    ig = IntegratedGradients(model)
    baseline = torch.zeros_like(x)
    attribution, delta = ig.attribute(
        x,
        baselines=baseline,
        target=0,
        n_steps=IG_STEPS,
        return_convergence_delta=True,
    )
    # agregacja kanałów: |attr|; zachowujemy też mapę ze znakiem (suma po kanałach)
    signed = attribution.squeeze(0).sum(dim=0).detach().cpu().numpy()
    magnitude = attribution.squeeze(0).abs().sum(dim=0).detach().cpu().numpy()
    return {
        'signed': signed,
        'magnitude': normalize_map(magnitude),
        'delta': float(delta.abs().mean().item()),
    }


def deletion_curves(model, x, importance_map, n_steps=DELETION_STEPS, seed=SEED):
    """Usuwa bloki przestrzenne wg ważności Grad-CAM vs kolejność losowa.

    Porównujemy przebieg pośredni (AUC krzywej i logit po ~30% regionów),
    bo pełne zamaskowanie obrazu daje ten sam wynik niezależnie od kolejności.
    """
    h, w = importance_map.shape
    gh, gw = 8, 8
    cell_h, cell_w = h // gh, w // gw
    scores = []
    coords = []
    for i in range(gh):
        for j in range(gw):
            y0, y1 = i * cell_h, (i + 1) * cell_h if i < gh - 1 else h
            x0, x1 = j * cell_w, (j + 1) * cell_w if j < gw - 1 else w
            scores.append(float(importance_map[y0:y1, x0:x1].mean()))
            coords.append((y0, y1, x0, x1))

    ranked = sorted(range(len(scores)), key=lambda k: scores[k], reverse=True)
    rng = random.Random(seed)
    random_order = list(range(len(scores)))
    rng.shuffle(random_order)

    baseline_val = 0.0  # zero po normalizacji ImageNet

    def run_order(order):
        xm = x.clone()
        outs = [predict(model, xm)['logit']]
        step = max(1, len(order) // n_steps)
        groups = [order[i:i + step] for i in range(0, len(order), step)]
        for group in groups:
            xm = xm.clone()
            for idx in group:
                y0, y1, x0, x1 = coords[idx]
                xm[:, :, y0:y1, x0:x1] = baseline_val
            outs.append(predict(model, xm)['logit'])
        return outs

    importance = run_order(ranked)
    random_vals = run_order(random_order)
    mid = max(1, len(importance) // 3)

    return {
        'importance': importance,
        'random': random_vals,
        'n_regions': len(scores),
        'auc_importance': float(np.trapezoid(importance)),
        'auc_random': float(np.trapezoid(random_vals)),
        'logit_after_30pct_importance': float(importance[mid]),
        'logit_after_30pct_random': float(random_vals[mid]),
    }


def select_samples(model):
    """Wybiera poprawnego pingwina, żółwia oraz dwa błędy z testu."""
    tfm = eval_transform()
    records = []
    for label, idx in CLASS_TO_IDX.items():
        folder = DATA_DIR / 'test' / label
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                continue
            x, _ = load_tensor(path)
            pred = predict(model, x)
            records.append({
                'path': str(path),
                'file': path.name,
                'true': label,
                'true_idx': idx,
                **pred,
                'correct': pred['pred'] == label,
            })

    correct_penguin = [r for r in records if r['true'] == 'penguin' and r['correct']]
    correct_turtle = [r for r in records if r['true'] == 'turtle' and r['correct']]
    errors = [r for r in records if not r['correct']]

    # najbardziej pewne poprawne (pingwin: niski P(turtle); żółw: wysoki P(turtle))
    correct_penguin.sort(key=lambda r: r['p_turtle'])
    correct_turtle.sort(key=lambda r: r['p_turtle'], reverse=True)

    chosen = []
    if correct_penguin:
        chosen.append({**correct_penguin[0], 'role': 'poprawny_penguin'})
    if correct_turtle:
        chosen.append({**correct_turtle[0], 'role': 'poprawny_turtle'})

    # preferowane błędy z planu
    prefer = {'image_id_021.jpg', 'image_id_034.jpg'}
    preferred_errors = [r for r in errors if r['file'] in prefer]
    other_errors = [r for r in errors if r['file'] not in prefer]
    for r in preferred_errors + other_errors:
        if len([c for c in chosen if c.get('role', '').startswith('blad')]) >= 2:
            break
        role = 'blad_penguin_jako_turtle' if r['true'] == 'penguin' else 'blad_turtle_jako_penguin'
        chosen.append({**r, 'role': role})

    if len(chosen) < 3:
        raise RuntimeError(f'Za mało próbek do XAI (znaleziono {len(chosen)}).')
    return chosen


def plot_sample_panel(rgb, cam, ig_mag, ig_signed, meta, save_path):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    axes[0].imshow(rgb)
    axes[0].set_title('Wejście 224×224')
    axes[1].imshow(overlay_heatmap(rgb, cam))
    axes[1].set_title('Grad-CAM')
    axes[2].imshow(overlay_heatmap(rgb, ig_mag))
    axes[2].set_title('IG |atr|')
    vmax = np.percentile(np.abs(ig_signed), 99) + 1e-8
    axes[3].imshow(ig_signed, cmap='bwr', vmin=-vmax, vmax=vmax)
    axes[3].set_title('IG znak')
    for ax in axes:
        ax.axis('off')
    fig.suptitle(
        f"{meta['file']} | true={meta['true']} pred={meta['pred']} "
        f"P(turtle)={meta['p_turtle']:.3f} | {meta['role']}",
        fontsize=11,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_comparison_grid(panels, save_path):
    n = len(panels)
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.2 * n))
    if n == 1:
        axes = np.array([axes])
    for row, p in enumerate(panels):
        axes[row, 0].imshow(p['rgb'])
        axes[row, 0].set_ylabel(p['label'], fontsize=9)
        axes[row, 0].set_title('Obraz' if row == 0 else '')
        axes[row, 1].imshow(p['cam_overlay'])
        axes[row, 1].set_title('Grad-CAM' if row == 0 else '')
        axes[row, 2].imshow(p['ig_overlay'])
        axes[row, 2].set_title('Integrated Gradients' if row == 0 else '')
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_deletion(curves_by_sample, save_path):
    fig, axes = plt.subplots(1, len(curves_by_sample), figsize=(4.2 * len(curves_by_sample), 3.6), squeeze=False)
    for ax, item in zip(axes[0], curves_by_sample):
        xs = list(range(len(item['importance'])))
        ax.plot(xs, item['importance'], marker='o', label='wg Grad-CAM')
        ax.plot(xs, item['random'], marker='o', label='losowo')
        ax.set_title(item['file'], fontsize=9)
        ax.set_xlabel('Kroki usuwania regionów')
        ax.set_ylabel('Logit (turtle)')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def main():
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f'Brak wag: {WEIGHTS_PATH}')

    model = load_model()
    samples = select_samples(model)
    print(f'Wybrane próbki ({len(samples)}):')
    for s in samples:
        print(f"  [{s['role']}] {s['file']} true={s['true']} pred={s['pred']} P={s['p_turtle']:.3f}")

    panel_data = []
    deletion_plots = []
    meta_samples = []

    for s in samples:
        x, rgb = load_tensor(s['path'])
        x = x.requires_grad_(True)
        cam = compute_gradcam(model, x)
        ig = compute_ig(model, x)
        stem = Path(s['file']).stem
        panel_path = OUT_DIR / f'panel_{stem}.png'
        plot_sample_panel(rgb, cam, ig['magnitude'], ig['signed'], s, panel_path)

        cam_overlay = overlay_heatmap(rgb, cam)
        ig_overlay = overlay_heatmap(rgb, ig['magnitude'])
        panel_data.append({
            'rgb': rgb,
            'cam_overlay': cam_overlay,
            'ig_overlay': ig_overlay,
            'label': f"{s['file']}\n{s['true']}→{s['pred']} ({s['p_turtle']:.2f})",
        })

        # deletion tylko dla logitów wyjaśnianych (turtle)
        curves = deletion_curves(model, x.detach(), cam)
        deletion_plots.append({'file': s['file'], **curves})

        meta_samples.append({
            'role': s['role'],
            'file': s['file'],
            'path': s['path'],
            'true': s['true'],
            'pred': s['pred'],
            'logit': s['logit'],
            'p_turtle': s['p_turtle'],
            'correct': s['correct'],
            'ig_convergence_delta': ig['delta'],
            'panel': str(panel_path.relative_to(PROJECT_DIR)),
            'deletion_auc_importance': curves['auc_importance'],
            'deletion_auc_random': curves['auc_random'],
            'deletion_logit_after_30pct_importance': curves['logit_after_30pct_importance'],
            'deletion_logit_after_30pct_random': curves['logit_after_30pct_random'],
        })
        print(
            f"  IG delta={ig['delta']:.4f} | deletion AUC CAM={curves['auc_importance']:.2f} "
            f"vs random={curves['auc_random']:.2f} | logit@30% CAM={curves['logit_after_30pct_importance']:.2f} "
            f"vs random={curves['logit_after_30pct_random']:.2f}"
        )

    comparison_path = OUT_DIR / 'porownanie_gradcam_ig.png'
    plot_comparison_grid(panel_data, comparison_path)

    deletion_path = OUT_DIR / 'deletion_test.png'
    plot_deletion(deletion_plots, deletion_path)

    meta = {
        'seed': SEED,
        'device': str(device),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'model': 'EfficientNetV2-B0',
        'weights': str(WEIGHTS_PATH.relative_to(PROJECT_DIR)),
        'img_size': IMG_SIZE,
        'explained_output': 'logit klasy pozytywnej turtle (target=0, wyjście [B,1])',
        'methods': {
            'grad_cam': {
                'library': 'captum.attr.LayerGradCam',
                'layer': GRADCAM_LAYER,
                'relu_attributions': True,
            },
            'integrated_gradients': {
                'library': 'captum.attr.IntegratedGradients',
                'baseline': 'zeros_like(x) po normalizacji ImageNet',
                'n_steps': IG_STEPS,
            },
            'deletion_test': {
                'grid': '8x8',
                'steps': DELETION_STEPS,
                'mask_value': 0.0,
                'comparison': 'kolejność wg Grad-CAM vs losowa',
            },
        },
        'versions': {
            'torch': torch.__version__,
            'timm': timm.__version__,
            'captum': captum.__version__,
            'numpy': np.__version__,
        },
        'samples': meta_samples,
        'figures': {
            'comparison': str(comparison_path.relative_to(PROJECT_DIR)),
            'deletion': str(deletion_path.relative_to(PROJECT_DIR)),
        },
    }
    meta_path = OUT_DIR / 'xai_meta.json'
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nZapisano: {meta_path}')
    print(f'Porównanie: {comparison_path}')
    print(f'Deletion: {deletion_path}')


if __name__ == '__main__':
    main()
