"""
SNiUG - Wizyjna kategoryzacja zwierząt: klasyfikacja obrazów pingwinów i żółwi.
Transfer learning na ResNet-18 (PyTorch, GPU).

Uruchomienie (z folderu projektu):
    .venv\\Scripts\\python.exe sniug_projekt.py
Trenuje ResNet-18 (512 cech), SmallCNN (64 cechy) i EfficientNetV2-B0 (1280 cech) na folderach
dane/train, dane/valid i dane/test (JPG i PNG).
Zbiór testowy jest liczony raz, po wyborze modelu na walidacji.

Wyniki (wykresy PNG + wyniki.json) trafiają do folderu wyniki/.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# --- Ścieżki ---
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / 'dane'
TRAIN_DIR = DATA_DIR / 'train'
VAL_DIR = DATA_DIR / 'valid'
SPLIT_PATH = DATA_DIR / 'podzial.json'
EDA_GROUPS_PATH = PROJECT_DIR / 'wyniki' / 'eda' / 'eda_wyniki.json'
MODELS_DIR = PROJECT_DIR / 'models'
RESULTS_DIR = PROJECT_DIR / 'wyniki'

# --- Konfiguracja eksperymentu ---
SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 2

# Hiperparametry uczenia dwuetapowego
STAGE1_EPOCHS = 10        # etap 1: tylko warstwa fc
STAGE1_LR = 1e-3
STAGE2_EPOCHS = 15        # etap 2: odmrożony layer4 + fc
STAGE2_LR_BACKBONE = 1e-4
STAGE2_LR_HEAD = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 5              # early stopping (na podstawie val loss)
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15

# Mała CNN trenowana od zera (64 cechy zamiast 512 w ResNet-18)
SMALL_CNN_EPOCHS = 40
SMALL_CNN_LR = 1e-3
SMALL_CNN_FEATURES = 64

# EfficientNetV2-B0 (timm): ImageNet pretrained, 1280 cech
EFFICIENTNET_V2_B0_NAME = 'tf_efficientnetv2_b0'
EFFICIENTNET_V2_B0_FEATURES = 1280
CLASS_TO_IDX = {'penguin': 0, 'turtle': 1}

# Konfiguracja oryginalnego kodu z Colaba (punkt odniesienia)
BASELINE_IMG_SIZE = 640
BASELINE_EPOCHS = 5
BASELINE_LR = 1e-4

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================================================================
# Dane
# =====================================================================
class ImageListDataset(Dataset):
    def __init__(self, samples, transform):
        # samples: lista (ścieżka absolutna, etykieta)
        self.samples = samples
        self.transform = transform
        self.class_to_idx = CLASS_TO_IDX

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = Image.open(path).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, label


IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}


def folder_samples(split):
    samples = []
    for label, index in CLASS_TO_IDX.items():
        folder = DATA_DIR / split / label
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                samples.append((str(path), index))
    return samples


def split_counts():
    counts = {}
    for split in ('train', 'valid', 'test'):
        counts[split] = {
            label: sum(1 for _, index in folder_samples(split) if index == CLASS_TO_IDX[label])
            for label in CLASS_TO_IDX
        }
    return counts


def make_loaders(img_size, batch_size=BATCH_SIZE, seed=SEED, split=None):
    train_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    eval_transforms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    def loader(name, transform, shuffle):
        dataset = ImageListDataset(folder_samples(name), transform)
        kwargs = dict(batch_size=batch_size, shuffle=shuffle, num_workers=NUM_WORKERS, pin_memory=True)
        if NUM_WORKERS:
            kwargs['persistent_workers'] = True
        if shuffle:
            kwargs['generator'] = torch.Generator().manual_seed(seed)
        return DataLoader(dataset, **kwargs)

    return (
        loader('train', train_transforms, True),
        loader('valid', eval_transforms, False),
        loader('test', eval_transforms, False),
    )


# =====================================================================
# Model
# =====================================================================
class PenguinTurtleResNet(nn.Module):
    def __init__(self, freeze_base=True, freeze_bn=True):
        super().__init__()
        self.freeze_bn = freeze_bn

        # Pobranie wstępnie wytrenowanego modelu ResNet-18
        weights = models.ResNet18_Weights.DEFAULT
        self.base_model = models.resnet18(weights=weights)

        # Zamrożenie warstw ekstraktora cech
        if freeze_base:
            for param in self.base_model.parameters():
                param.requires_grad = False

        # Modyfikacja warstwy wyjściowej (fc) dla klasyfikacji binarnej
        in_features = self.base_model.fc.in_features
        self.base_model.fc = nn.Linear(in_features, 1)

    def unfreeze_layer4(self):
        # Odmrożenie ostatniego bloku rezydualnego (fine-tuning)
        for param in self.base_model.layer4.parameters():
            param.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        # BatchNorm w zamrożonych warstwach zachowuje statystyki z ImageNet,
        # zamiast nadpisywać je statystykami z małych batchy (16 zdjęć)
        if mode and self.freeze_bn:
            for module in self.base_model.modules():
                if isinstance(module, nn.BatchNorm2d) and not module.weight.requires_grad:
                    module.eval()
        return self

    def forward(self, x):
        return self.base_model(x)


class SmallCNN(nn.Module):
    """Cztery bloki splotowe i klasyfikator na 64 cechach. Trenowana od zera."""

    def __init__(self, n_features=SMALL_CNN_FEATURES):
        super().__init__()
        channels = [3, 16, 32, 48, n_features]
        layers = []
        for in_channels, out_channels in zip(channels, channels[1:]):
            layers.extend([
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(n_features, 1)
        self.n_features = n_features

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


class PenguinTurtleEfficientNetV2B0(nn.Module):
    """EfficientNetV2-B0 (timm) z klasyfikatorem binarnym i dwuetapowym fine-tuningiem."""

    def __init__(self, freeze_base=True, freeze_bn=True):
        super().__init__()
        self.freeze_bn = freeze_bn
        self.base_model = timm.create_model(
            EFFICIENTNET_V2_B0_NAME, pretrained=True, num_classes=1
        )
        self.n_features = self.base_model.num_features

        if freeze_base:
            for param in self.base_model.parameters():
                param.requires_grad = False
            for param in self.base_model.classifier.parameters():
                param.requires_grad = True

    def unfreeze_last_stage(self):
        # Ostatni stage blocks + conv_head/bn2 (odpowiednik layer4 w ResNet)
        for module in (self.base_model.blocks[-1], self.base_model.conv_head, self.base_model.bn2):
            for param in module.parameters():
                param.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_bn:
            for module in self.base_model.modules():
                if isinstance(module, nn.BatchNorm2d) and (
                    module.weight is None or not module.weight.requires_grad
                ):
                    module.eval()
        return self

    def forward(self, x):
        return self.base_model(x)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def sanity_check(img_size):
    # Test pojedynczego przebiegu w przód: kształty tensorów i brak NaN/Inf
    model = PenguinTurtleResNet(freeze_base=True)
    total_params, trainable_params = count_params(model)
    dummy_input = torch.randn(BATCH_SIZE, 3, img_size, img_size)
    model.eval()
    with torch.no_grad():
        output = model(dummy_input)
    assert not torch.isnan(output).any(), "wykryto wartości NaN w wyjściu modelu!"
    assert not torch.isinf(output).any(), "wykryto wartości Inf w wyjściu modelu!"
    print(f"Parametry: {total_params:,} (trenowalne w etapie 1: {trainable_params:,})")
    print(f"Tensor wejściowy: {list(dummy_input.shape)} -> wyjściowy: {list(output.shape)}. Brak NaN/Inf.")


# =====================================================================
# Trening i ewaluacja
# =====================================================================
criterion = nn.BCEWithLogitsLoss()


def count_correct(outputs, labels):
    # Stosujemy funkcję sigmoidalną i próg 0.5, aby uzyskać klasy 0 lub 1.
    preds = (torch.sigmoid(outputs) > 0.5).float()
    return (preds.squeeze(1) == labels).sum().item()


def train_one_epoch(model, loader, optimizer):
    model.train()
    running_loss, running_corrects = 0.0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.float().to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels.unsqueeze(1))
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        running_corrects += count_correct(outputs, labels)
    n = len(loader.dataset)
    return running_loss / n, running_corrects / n


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    running_loss, running_corrects = 0.0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.float().to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels.unsqueeze(1))

        running_loss += loss.item() * images.size(0)
        running_corrects += count_correct(outputs, labels)
    n = len(loader.dataset)
    return running_loss / n, running_corrects / n


def new_history():
    return {'stage': [], 'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}


def new_best():
    return {'val_loss': float('inf'), 'val_acc': 0.0, 'train_acc': 0.0, 'epoch': 0, 'weights': None}


def record_epoch(history, stage, train_loss, train_acc, val_loss, val_acc):
    history['stage'].append(stage)
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)


def log_epoch(label, epoch, num_epochs, train_loss, train_acc, val_loss, val_acc, improved):
    print(f"[{label}] Epoka {epoch:2d}/{num_epochs} | "
          f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
          + ("  <- najlepszy" if improved else ""))


def fit(model, loaders, optimizer, scheduler, num_epochs, stage, history, best,
        patience=None, save_path=None, verbose=True):
    train_loader, val_loader = loaders
    epochs_without_improvement = 0

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer)
        val_loss, val_acc = evaluate(model, val_loader)
        scheduler.step()
        record_epoch(history, stage, train_loss, train_acc, val_loss, val_acc)

        # Najlepszy model wybieramy po val loss (stabilniejsza niż accuracy przy 72 obrazach)
        improved = val_loss < best['val_loss']
        if improved:
            best.update(val_loss=val_loss, val_acc=val_acc, train_acc=train_acc,
                        epoch=len(history['val_loss']), weights=copy.deepcopy(model.state_dict()))
            epochs_without_improvement = 0
            if save_path is not None:
                torch.save(model.state_dict(), save_path)
        else:
            epochs_without_improvement += 1

        if verbose:
            prefix = f"Etap {stage}" if stage else "CNN"
            log_epoch(prefix, epoch + 1, num_epochs, train_loss, train_acc, val_loss, val_acc, improved)

        if patience is not None and epochs_without_improvement >= patience:
            if verbose:
                print(f"Early stopping: brak poprawy val loss przez {patience} epok.")
            break


def run_stage1(model, loaders, history, best, **kwargs):
    # Etap 1: trenowana jest tylko warstwa fc (ekstraktor cech zamrożony)
    optimizer = optim.AdamW(model.base_model.fc.parameters(), lr=STAGE1_LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STAGE1_EPOCHS)
    fit(model, loaders, optimizer, scheduler, STAGE1_EPOCHS, 1, history, best, **kwargs)


def run_stage2(model, loaders, history, best, **kwargs):
    # Etap 2: odmrożony layer4 z niższym LR niż klasyfikator
    model.unfreeze_layer4()
    optimizer = optim.AdamW([
        {'params': model.base_model.layer4.parameters(), 'lr': STAGE2_LR_BACKBONE},
        {'params': model.base_model.fc.parameters(), 'lr': STAGE2_LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STAGE2_EPOCHS)
    fit(model, loaders, optimizer, scheduler, STAGE2_EPOCHS, 2, history, best,
        patience=PATIENCE, **kwargs)


def run_pipeline(img_size, save_path=None, verbose=False, split=None):
    # Pełny trening (etap 1 + etap 2). Ewaluacja testu jest poza tą funkcją.
    set_seed(SEED)
    loaders = make_loaders(img_size, split=split)
    model = PenguinTurtleResNet(freeze_base=True).to(device)
    history, best = new_history(), new_best()

    start = time.perf_counter()
    run_stage1(model, loaders[:2], history, best, save_path=save_path, verbose=verbose)
    run_stage2(model, loaders[:2], history, best, save_path=save_path, verbose=verbose)
    elapsed = time.perf_counter() - start

    model.load_state_dict(best['weights'])
    total, trainable = count_params(model)
    return {'model': model, 'loaders': loaders, 'history': history, 'best': best, 'time': elapsed,
            'trainable_params': trainable, 'total_params': total, 'n_features': 512, 'img_size': img_size}


def run_small_cnn(img_size, save_path=None, verbose=False, split=None):
    set_seed(SEED)
    loaders = make_loaders(img_size, split=split)
    model = SmallCNN().to(device)
    history, best = new_history(), new_best()
    optimizer = optim.AdamW(model.parameters(), lr=SMALL_CNN_LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=SMALL_CNN_EPOCHS)

    start = time.perf_counter()
    fit(model, loaders[:2], optimizer, scheduler, SMALL_CNN_EPOCHS, 0, history, best,
        patience=PATIENCE, save_path=save_path, verbose=verbose)
    elapsed = time.perf_counter() - start

    model.load_state_dict(best['weights'])
    total, trainable = count_params(model)
    return {'model': model, 'loaders': loaders, 'history': history, 'best': best, 'time': elapsed,
            'trainable_params': trainable, 'total_params': total, 'n_features': model.n_features,
            'img_size': img_size}


def run_efficientnet_stage1(model, loaders, history, best, **kwargs):
    optimizer = optim.AdamW(model.base_model.classifier.parameters(), lr=STAGE1_LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STAGE1_EPOCHS)
    fit(model, loaders, optimizer, scheduler, STAGE1_EPOCHS, 1, history, best, **kwargs)


def run_efficientnet_stage2(model, loaders, history, best, **kwargs):
    model.unfreeze_last_stage()
    backbone_params = list(model.base_model.blocks[-1].parameters())
    backbone_params += list(model.base_model.conv_head.parameters())
    backbone_params += list(model.base_model.bn2.parameters())
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': STAGE2_LR_BACKBONE},
        {'params': model.base_model.classifier.parameters(), 'lr': STAGE2_LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STAGE2_EPOCHS)
    fit(model, loaders, optimizer, scheduler, STAGE2_EPOCHS, 2, history, best,
        patience=PATIENCE, **kwargs)


def run_efficientnet_v2_b0(img_size, save_path=None, verbose=False, split=None):
    set_seed(SEED)
    loaders = make_loaders(img_size, split=split)
    model = PenguinTurtleEfficientNetV2B0(freeze_base=True).to(device)
    history, best = new_history(), new_best()

    start = time.perf_counter()
    run_efficientnet_stage1(model, loaders[:2], history, best, save_path=save_path, verbose=verbose)
    run_efficientnet_stage2(model, loaders[:2], history, best, save_path=save_path, verbose=verbose)
    elapsed = time.perf_counter() - start

    model.load_state_dict(best['weights'])
    total, trainable = count_params(model)
    return {'model': model, 'loaders': loaders, 'history': history, 'best': best, 'time': elapsed,
            'trainable_params': trainable, 'total_params': total, 'n_features': model.n_features,
            'img_size': img_size}


def run_baseline(verbose=False):
    # Oryginalny kod z Colaba: 640x640, tylko fc, LR 1e-4, 5 epok, BatchNorm w trybie train,
    # wybór modelu po val accuracy. Ten sam seed, żeby porównanie było uczciwe.
    set_seed(SEED)
    loaders = make_loaders(BASELINE_IMG_SIZE)
    model = PenguinTurtleResNet(freeze_base=True, freeze_bn=False).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=BASELINE_LR, weight_decay=WEIGHT_DECAY)
    history, best = new_history(), new_best()

    start = time.perf_counter()
    for epoch in range(BASELINE_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, loaders[0], optimizer)
        val_loss, val_acc = evaluate(model, loaders[1])
        record_epoch(history, 0, train_loss, train_acc, val_loss, val_acc)
        improved = val_acc > best['val_acc']
        if improved:
            best.update(val_loss=val_loss, val_acc=val_acc, train_acc=train_acc,
                        epoch=epoch + 1, weights=copy.deepcopy(model.state_dict()))
        if verbose:
            log_epoch("Baseline", epoch + 1, BASELINE_EPOCHS, train_loss, train_acc, val_loss, val_acc, improved)
    elapsed = time.perf_counter() - start

    model.load_state_dict(best['weights'])
    return {'model': model, 'loaders': loaders, 'history': history, 'best': best, 'time': elapsed,
            'trainable_params': count_params(model)[1], 'img_size': BASELINE_IMG_SIZE}


# =====================================================================
# Metryki
# =====================================================================
@torch.no_grad()
def predict_proba(model, loader):
    # Zwraca prawdopodobieństwa klasy pozytywnej (1) oraz prawdziwe etykiety
    model.eval()
    probs, targets = [], []
    for images, labels in loader:
        outputs = model(images.to(device, non_blocking=True))
        probs.append(torch.sigmoid(outputs).squeeze(1).cpu())
        targets.append(labels)
    return torch.cat(probs).numpy(), torch.cat(targets).numpy()


def compute_metrics(model, loader):
    dataset = loader.dataset
    class_names = list(dataset.class_to_idx)
    probs, targets = predict_proba(model, loader)
    preds = (probs > 0.5).astype(int)
    fpr, tpr, _ = roc_curve(targets, probs)

    # val_loader nie miesza danych, więc kolejność = dataset.samples
    misclassified = []
    for i in np.flatnonzero(preds != targets):
        path, label = dataset.samples[i]
        misclassified.append({'file': Path(path).name, 'path': str(path), 'true': class_names[label],
                              'pred': class_names[preds[i]], 'p_positive': float(probs[i])})

    return {
        'class_names': class_names,
        'positive_class': class_names[1],
        'accuracy': accuracy_score(targets, preds),
        'roc_auc': roc_auc_score(targets, probs),
        'precision': precision_score(targets, preds, zero_division=0),
        'recall': recall_score(targets, preds, zero_division=0),
        'f1': f1_score(targets, preds, zero_division=0),
        'confusion_matrix': confusion_matrix(targets, preds).tolist(),
        'roc_curve': {'fpr': fpr.tolist(), 'tpr': tpr.tolist()},
        'misclassified': misclassified,
    }


# =====================================================================
# Wykresy
# =====================================================================
def plot_history(history, title, save_path):
    epochs = range(1, len(history['train_loss']) + 1)
    stage1_end = history['stage'].count(1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric, label in zip(axes, ('loss', 'acc'), ('Loss', 'Accuracy')):
        ax.plot(epochs, history[f'train_{metric}'], marker='o', label='Train')
        ax.plot(epochs, history[f'val_{metric}'], marker='o', label='Val')
        if stage1_end:
            ax.axvline(stage1_end + 0.5, color='gray', linestyle='--', label='Odmrożenie layer4')
        ax.set_xlabel('Epoka')
        ax.set_ylabel(label)
        ax.set_title(f'{label} {title}')
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_roc_cm(metrics, save_path, title='Macierz pomyłek'):
    class_names = metrics['class_names']
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    roc = metrics['roc_curve']
    axes[0].plot(roc['fpr'], roc['tpr'], linewidth=2, label=f"ROC (AUC = {metrics['roc_auc']:.4f})")
    axes[0].plot([0, 1], [0, 1], color='gray', linestyle='--', label='Klasyfikator losowy (AUC = 0.5)')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title(f"Krzywa ROC (klasa pozytywna: {metrics['positive_class']})")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc='lower right')

    cm = np.array(metrics['confusion_matrix'])
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=axes[1], cmap='Blues', colorbar=False)
    axes[1].set_title(title)

    plt.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_misclassified(metrics, save_path):
    errors = metrics['misclassified']
    if not errors:
        return
    fig, axes = plt.subplots(1, len(errors), figsize=(4.5 * len(errors), 4.8), squeeze=False)
    for ax, err in zip(axes[0], errors):
        ax.imshow(Image.open(err['path']).convert('RGB'))
        ax.set_title(f"{err['file']}\nprawdziwa: {err['true']} | predykcja: {err['pred']}\n"
                     f"P({metrics['positive_class']}) = {err['p_positive']:.3f}", fontsize=10)
        ax.axis('off')
    plt.tight_layout()
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


def plot_comparison(runs, save_path):
    names = list(runs)
    metric_keys = [('accuracy', 'Accuracy'), ('roc_auc', 'ROC AUC'), ('f1', 'F1-Score')]
    x = np.arange(len(names))
    width = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={'width_ratios': [2, 1]})
    for i, (key, label) in enumerate(metric_keys):
        values = [runs[n]['metrics'][key] for n in names]
        bars = axes[0].bar(x + (i - 1) * width, values, width, label=label)
        axes[0].bar_label(bars, fmt='%.3f', fontsize=8, padding=2)
    axes[0].set_xticks(x, names)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel('Wartość metryki (zbiór walidacyjny)')
    axes[0].set_title('Porównanie jakości modeli')
    axes[0].legend(loc='lower right')
    axes[0].grid(axis='y', alpha=0.3)

    for name in names:
        roc = runs[name]['metrics']['roc_curve']
        axes[1].plot(roc['fpr'], roc['tpr'], linewidth=2,
                     label=f"{name} (AUC = {runs[name]['metrics']['roc_auc']:.3f})")
    axes[1].plot([0, 1], [0, 1], color='gray', linestyle='--')
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('Krzywe ROC')
    axes[1].legend(loc='lower right', fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# =====================================================================
# Raportowanie
# =====================================================================
def summarize(run, test_metrics=None):
    best = run['best']
    summary = {
        'img_size': run['img_size'],
        'n_features': run.get('n_features'),
        'total_params': run.get('total_params'),
        'epochs_trained': len(run['history']['val_loss']),
        'best_epoch': best['epoch'],
        'best_val_loss': best['val_loss'],
        'best_val_acc': best['val_acc'],
        'best_train_acc': best['train_acc'],
        'train_time_s': run['time'],
        'trainable_params': run['trainable_params'],
        'history': run['history'],
        'val_metrics': run['metrics'],
    }
    if test_metrics is not None:
        summary['test_metrics'] = test_metrics
    return summary


def print_model_comparison(runs):
    header = (f"{'Model':<18} | {'Cechy':>6} | {'Parametry':>12} | {'Val acc':>8} | {'Test acc':>8} | "
              f"{'Test AUC':>8} | {'Test F1':>8} | {'Czas [s]':>8}")
    print(f"\n{header}")
    print("-" * len(header))
    for name, run in runs.items():
        val_m, test_m = run['val_metrics'], run['test_metrics']
        print(f"{name:<18} | {run['n_features']:>6} | {run['total_params']:>12,} | {val_m['accuracy']:>8.4f} | "
              f"{test_m['accuracy']:>8.4f} | {test_m['roc_auc']:>8.4f} | {test_m['f1']:>8.4f} | "
              f"{run['train_time_s']:>8.1f}")


def main():
    parser = argparse.ArgumentParser(
        description='SNiUG: ResNet-18 vs SmallCNN vs EfficientNetV2-B0 na folderach train/valid/test'
    )
    parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'brak'
    counts = split_counts()
    print(f"Urządzenie: {device} ({gpu}) | Seed: {SEED} | Rozmiar wejścia: {IMG_SIZE}x{IMG_SIZE}")
    for name in ('train', 'valid', 'test'):
        per_class = counts[name]
        print(f"  {name:>5}: {sum(per_class.values())} (penguin {per_class['penguin']}, turtle {per_class['turtle']})")

    runs = {}
    test_by_name = {}

    print(f"\n=== ResNet-18 ({IMG_SIZE}x{IMG_SIZE}, 512 cech) ===")
    resnet = run_pipeline(IMG_SIZE, save_path=MODELS_DIR / 'best_model.pth', verbose=True)
    resnet['metrics'] = compute_metrics(resnet['model'], resnet['loaders'][1])
    resnet_test = compute_metrics(resnet['model'], resnet['loaders'][2])
    runs['ResNet-18'] = summarize(resnet, resnet_test)
    test_by_name['ResNet-18'] = resnet_test
    plot_history(resnet['history'], 'ResNet-18', RESULTS_DIR / 'krzywe_resnet_podzial.png')
    plot_roc_cm(resnet_test, RESULTS_DIR / 'roc_test_resnet.png', title='Macierz pomyłek (test, ResNet-18)')

    print(f"\n=== Mała CNN ({SMALL_CNN_FEATURES} cech, trening od zera) ===")
    cnn = run_small_cnn(IMG_SIZE, save_path=MODELS_DIR / 'small_cnn.pth', verbose=True)
    cnn['metrics'] = compute_metrics(cnn['model'], cnn['loaders'][1])
    cnn_test = compute_metrics(cnn['model'], cnn['loaders'][2])
    runs['Mala CNN'] = summarize(cnn, cnn_test)
    test_by_name['Mała CNN'] = cnn_test
    plot_history(cnn['history'], f'SmallCNN ({SMALL_CNN_FEATURES} cech)', RESULTS_DIR / 'krzywe_cnn.png')
    plot_roc_cm(cnn_test, RESULTS_DIR / 'roc_test_cnn.png', title='Macierz pomyłek (test, mała CNN)')

    print(f"\n=== EfficientNetV2-B0 ({IMG_SIZE}x{IMG_SIZE}, {EFFICIENTNET_V2_B0_FEATURES} cech) ===")
    eff = run_efficientnet_v2_b0(IMG_SIZE, save_path=MODELS_DIR / 'efficientnet_v2_b0.pth', verbose=True)
    eff['metrics'] = compute_metrics(eff['model'], eff['loaders'][1])
    eff_test = compute_metrics(eff['model'], eff['loaders'][2])
    runs['EfficientNetV2-B0'] = summarize(eff, eff_test)
    test_by_name['EfficientNetV2-B0'] = eff_test
    plot_history(eff['history'], 'EfficientNetV2-B0', RESULTS_DIR / 'krzywe_efficientnet_v2_b0.png')
    plot_roc_cm(eff_test, RESULTS_DIR / 'roc_test_efficientnet_v2_b0.png',
                title='Macierz pomyłek (test, EfficientNetV2-B0)')

    print_model_comparison(runs)
    for name, metrics in test_by_name.items():
        print(f"\n{name}, zbiór testowy, macierz {metrics['class_names']}:\n{np.array(metrics['confusion_matrix'])}")
        for err in metrics['misclassified']:
            print(f"  Błąd: {err['file']} | prawdziwa: {err['true']} | predykcja: {err['pred']} | "
                  f"P({metrics['positive_class']}) = {err['p_positive']:.3f}")

    out = RESULTS_DIR / 'porownanie_test.json'
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'seed': SEED, 'device': gpu, 'split_counts': counts, 'runs': runs},
                  f, ensure_ascii=False, indent=2)
    print(f"\nWyniki zapisane w: {out}")


if __name__ == '__main__':
    main()
