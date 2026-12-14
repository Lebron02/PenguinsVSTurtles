"""
Test wydajności inferencji: pomiar czasu predykcji oraz zużycia pamięci RAM
dla ONNX Runtime (CPU) vs PyTorch (CPU i opcjonalnie GPU).

Uruchomienie:
    .venv\\Scripts\\python.exe scripts/benchmark_inference.py
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
import timm
import torch
import torch.nn as nn
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from app.inference import EfficientNetInferenceService, ONNX_PATH, WEIGHTS_PATH  # noqa: E402
from sniug_projekt import EFFICIENTNET_V2_B0_NAME, RESULTS_DIR  # noqa: E402

OUT_PATH = RESULTS_DIR / 'benchmark_inference.json'
WARMUP_RUNS = 10
TIMED_RUNS = 50


def rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def summarize_times(times_ms: list[float]) -> dict:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        'runs': len(times_ms),
        'mean_ms': round(float(arr.mean()), 3),
        'median_ms': round(float(np.median(arr)), 3),
        'p95_ms': round(float(np.percentile(arr, 95)), 3),
        'min_ms': round(float(arr.min()), 3),
        'max_ms': round(float(arr.max()), 3),
        'throughput_img_per_s': round(1000.0 / float(arr.mean()), 2),
    }


def benchmark_onnx(sample_input: np.ndarray) -> dict:
    gc.collect()
    mem_before = rss_mb()
    t_load0 = time.perf_counter()
    session = ort.InferenceSession(str(ONNX_PATH), providers=['CPUExecutionProvider'])
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    input_name = session.get_inputs()[0].name

    for _ in range(WARMUP_RUNS):
        session.run(None, {input_name: sample_input})

    times = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        session.run(None, {input_name: sample_input})
        times.append((time.perf_counter() - t0) * 1000.0)

    mem_after = rss_mb()
    return {
        'runtime': 'ONNX Runtime (CPU)',
        'load_time_ms': round(load_ms, 2),
        'rss_before_mb': round(mem_before, 2),
        'rss_after_mb': round(mem_after, 2),
        'rss_delta_mb': round(mem_after - mem_before, 2),
        **summarize_times(times),
    }


def benchmark_pytorch(sample_input: np.ndarray, device_name: str) -> dict:
    class _OfflineEffNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_model = timm.create_model(EFFICIENTNET_V2_B0_NAME, pretrained=False, num_classes=1)

        def forward(self, x):
            return self.base_model(x)

    dev = torch.device(device_name)
    gc.collect()
    mem_before = rss_mb()
    t_load0 = time.perf_counter()
    model = _OfflineEffNet().to(dev)
    state = torch.load(WEIGHTS_PATH, map_location=dev, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    x = torch.from_numpy(sample_input).to(dev)
    with torch.no_grad():
        for _ in range(WARMUP_RUNS):
            _ = model(x)
        if dev.type == 'cuda':
            torch.cuda.synchronize()

        times = []
        for _ in range(TIMED_RUNS):
            t0 = time.perf_counter()
            _ = model(x)
            if dev.type == 'cuda':
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)

    mem_after = rss_mb()
    result = {
        'runtime': f'PyTorch ({device_name.upper()})',
        'load_time_ms': round(load_ms, 2),
        'rss_before_mb': round(mem_before, 2),
        'rss_after_mb': round(mem_after, 2),
        'rss_delta_mb': round(mem_after - mem_before, 2),
        **summarize_times(times),
    }
    if dev.type == 'cuda':
        result['gpu_name'] = torch.cuda.get_device_name(0)
        result['vram_allocated_mb'] = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2)
    return result


def main() -> None:
    svc = EfficientNetInferenceService()
    sample_path = next((PROJECT_DIR / 'dane' / 'test' / 'penguin').glob('*.jpg'))
    img = Image.open(sample_path).convert('RGB')
    sample_input = svc.preprocess(img)

    results = [
        benchmark_onnx(sample_input),
        benchmark_pytorch(sample_input, 'cpu'),
    ]
    if torch.cuda.is_available():
        results.append(benchmark_pytorch(sample_input, 'cuda'))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        'model': 'EfficientNetV2-B0',
        'input_shape': list(sample_input.shape),
        'warmup_runs': WARMUP_RUNS,
        'timed_runs': TIMED_RUNS,
        'benchmarks': results,
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    header = f"{'Silnik':<22} | {'Load [ms]':>9} | {'Mean [ms]':>9} | {'P95 [ms]':>9} | {'img/s':>7} | {'RSS [MB]':>9}"
    print(header)
    print('-' * len(header))
    for r in results:
        print(
            f"{r['runtime']:<22} | {r['load_time_ms']:>9.1f} | {r['mean_ms']:>9.2f} | "
            f"{r['p95_ms']:>9.2f} | {r['throughput_img_per_s']:>7.1f} | {r['rss_after_mb']:>9.1f}"
        )
    print(f'\nRaport zapisany w: {OUT_PATH}')


if __name__ == '__main__':
    main()
