"""
SNiUG - Pogłębiona analiza eksploracyjna danych (EDA) dla zbioru pingwin / żółw.

Uruchomienie (z folderu projektu):
    .venv\\Scripts\\python.exe eda.py

Wyniki: wykresy PNG, eda_obrazy.csv (jedna linia na obraz) i eda_wyniki.json w folderze wyniki/eda/.
"""
import csv
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.models as models
import umap
from PIL import Image
from scipy import ndimage, stats
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from torchvision import transforms

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / 'dane'
OUT_DIR = PROJECT_DIR / 'wyniki' / 'eda'

SEED = 42
SPLITS = ('train', 'valid')
CLASSES = ('penguin', 'turtle')
CLASS_COLORS = {'penguin': 'tab:blue', 'turtle': 'tab:green'}

PADDING_ROW_STD = 4.0       # wiersz/kolumna o odchyleniu < 4 (skala 0-255) traktowana jako jednolity pasek
PADDING_FLAG_FRAC = 0.02    # obraz uznany za letterbox, jeśli paski zajmują > 2% powierzchni
DHASH_MAX_DIST = 6          # bliskie duplikaty: odległość Hamminga dHash (64 bity)
EMB_DUP_SIM = 0.95          # bliskie duplikaty: podobieństwo kosinusowe embeddingów
EMB_DUP_SIM_WITH_DHASH = 0.90  # niższy próg kosinusowy, jeśli dHash też wskazuje duplikat
KNN_K = 10                  # sąsiedzi do oceny spójności etykiet
SUSPECT_FRAC = 0.7          # podejrzana etykieta: >= 70% sąsiadów z innej klasy
TOP_OUTLIERS = 12

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =====================================================================
# 1. Inwentaryzacja i kontrola techniczna plików
# =====================================================================
def detect_padding(arr):
    # Jednolite paski (letterbox) przy krawędziach: liczba wierszy/kolumn o bardzo małej zmienności
    h, w = arr.shape[:2]
    row_uniform = arr.std(axis=(1, 2)) < PADDING_ROW_STD
    col_uniform = arr.std(axis=(0, 2)) < PADDING_ROW_STD

    def run_length(mask):
        idx = np.flatnonzero(~mask)
        return len(mask) if idx.size == 0 else int(idx[0])

    top, bottom = run_length(row_uniform), run_length(row_uniform[::-1])
    left, right = run_length(col_uniform), run_length(col_uniform[::-1])
    if top + bottom >= h or left + right >= w:
        return {'top': top, 'bottom': bottom, 'left': left, 'right': right, 'frac': 1.0, 'color': None}

    content_area = (h - top - bottom) * (w - left - right)
    frac = 1 - content_area / (h * w)
    pad_pixels = np.concatenate([arr[:top].reshape(-1, 3), arr[h - bottom:].reshape(-1, 3),
                                 arr[:, :left].reshape(-1, 3), arr[:, w - right:].reshape(-1, 3)])
    color = pad_pixels.mean(axis=0).round().astype(int).tolist() if len(pad_pixels) else None
    return {'top': top, 'bottom': bottom, 'left': left, 'right': right, 'frac': frac, 'color': color}


def dhash(img, size=8):
    gray = np.asarray(img.convert('L').resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def analyze_file(path, split, label):
    rec = {'id': f'{split}/{label}/{path.name}', 'split': split, 'label': label, 'file': path.name,
           'path': str(path), 'file_size_kb': path.stat().st_size / 1024, 'readable': True, 'error': ''}
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            rec.update(format=img.format, mode=img.mode, width=img.width, height=img.height)
            rgb = img.convert('RGB')
    except Exception as exc:
        rec.update(readable=False, error=repr(exc))
        return rec

    raw = rgb.tobytes()
    rec['md5'] = hashlib.md5(raw).hexdigest()
    arr = np.asarray(rgb, dtype=np.float32)
    rec['pixel_min'], rec['pixel_max'] = float(arr.min()), float(arr.max())
    rec['has_nan'] = bool(np.isnan(arr).any())

    pad = detect_padding(arr)
    rec.update(pad_top=pad['top'], pad_bottom=pad['bottom'], pad_left=pad['left'], pad_right=pad['right'],
               pad_frac=pad['frac'], pad_color=pad['color'], letterbox=pad['frac'] > PADDING_FLAG_FRAC)

    # Statystyki liczone tylko na treści obrazu (bez pasków letterbox)
    h, w = arr.shape[:2]
    content = rgb.crop((pad['left'], pad['top'], w - pad['right'], h - pad['bottom'])) if pad['frac'] < 1 else rgb
    c_arr = np.asarray(content, dtype=np.float32)
    gray = np.asarray(content.convert('L'), dtype=np.float32)
    hsv = np.asarray(content.convert('HSV'), dtype=np.float32)

    rec['content_width'], rec['content_height'] = content.width, content.height
    rec['aspect_content'] = content.width / content.height
    rec['brightness'] = float(gray.mean())
    rec['contrast'] = float(gray.std())
    rec['saturation'] = float(hsv[..., 1].mean() / 255)
    rec['sharpness'] = float(ndimage.laplace(gray).var())
    rec['mean_r'], rec['mean_g'], rec['mean_b'] = (float(v) for v in c_arr.reshape(-1, 3).mean(axis=0))
    rec['white_frac'] = float(((c_arr.min(axis=2) > 200)).mean())   # śnieg / lód / niebo
    mask = (hsv[..., 1] > 50) & (hsv[..., 2] > 50)
    rec['hue_hist'] = np.histogram(hsv[..., 0][mask], bins=18, range=(0, 256))[0].tolist()
    rec['dhash'] = dhash(content)
    return rec


def collect_records():
    records = []
    for split in SPLITS:
        for label in CLASSES:
            for path in sorted((DATA_DIR / split / label).iterdir()):
                if path.is_file():
                    records.append(analyze_file(path, split, label))
    return records


# =====================================================================
# 2. Embeddingi z ResNet-18 (wagi ImageNet, bez douczania)
# =====================================================================
@torch.no_grad()
def compute_embeddings(records):
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    feats = []
    for i in range(0, len(records), 32):
        batch = torch.stack([tf(Image.open(r['path']).convert('RGB')) for r in records[i:i + 32]])
        feats.append(model(batch.to(device)).cpu())
    return torch.cat(feats).numpy()


# =====================================================================
# 3. Wykresy pomocnicze
# =====================================================================
def save(fig, name):
    fig.savefig(OUT_DIR / name, dpi=110, bbox_inches='tight')
    plt.close(fig)


def image_grid(items, name, ncols=6, title=None, size=2.6):
    # items: lista (rekord, podpis)
    if not items:
        return
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows + 0.6), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, (rec, caption) in zip(axes.flat, items):
        ax.imshow(Image.open(rec['path']).convert('RGB'))
        ax.set_title(caption, fontsize=8)
    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    save(fig, name)


def scatter_by_label(ax, xy, records, title, s=14):
    for label in CLASSES:
        for split, marker in (('train', 'o'), ('valid', '^')):
            idx = [i for i, r in enumerate(records) if r['label'] == label and r['split'] == split]
            ax.scatter(xy[idx, 0], xy[idx, 1], s=s if split == 'train' else s * 1.8, marker=marker,
                       c=CLASS_COLORS[label], alpha=0.65 if split == 'train' else 0.95,
                       edgecolors='black' if split == 'valid' else 'none', linewidths=0.4,
                       label=f'{label} ({split})')
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


# =====================================================================
# 4. Analiza
# =====================================================================
def main():
    set_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    report = {'seed': SEED}

    print("1/6 Inwentaryzacja i kontrola plików...")
    records = collect_records()
    bad = [r for r in records if not r['readable']]
    good = [r for r in records if r['readable']]
    n = len(records)

    # --- Charakterystyka zbioru ---
    counts = {s: {c: sum(1 for r in records if r['split'] == s and r['label'] == c) for c in CLASSES} for s in SPLITS}
    report['counts'] = counts
    report['n_total'] = n
    report['unreadable'] = [{'id': r['id'], 'error': r['error']} for r in bad]
    report['formats'] = dict(Counter(f"{r.get('format')}/{r.get('mode')}" for r in good))
    report['sizes'] = dict(Counter(f"{r['width']}x{r['height']}" for r in good))
    report['file_size_kb'] = {c: {'median': float(np.median([r['file_size_kb'] for r in good if r['label'] == c])),
                                  'min': float(min(r['file_size_kb'] for r in good if r['label'] == c)),
                                  'max': float(max(r['file_size_kb'] for r in good if r['label'] == c))}
                              for c in CLASSES}
    report['pixel_range'] = [min(r['pixel_min'] for r in good), max(r['pixel_max'] for r in good)]
    report['any_nan'] = any(r['has_nan'] for r in good)
    report['constant_images'] = [r['id'] for r in good if r['contrast'] < 5]

    # Identyfikatory plików: czy numeracja jest wspólna dla klas i podziałów
    ids = defaultdict(set)
    for r in records:
        ids[(r['split'], r['label'])].add(r['file'])
    report['id_overlap'] = {
        'train_penguin_vs_turtle': len(ids[('train', 'penguin')] & ids[('train', 'turtle')]),
        'valid_penguin_vs_turtle': len(ids[('valid', 'penguin')] & ids[('valid', 'turtle')]),
        'train_vs_valid_same_name': len((ids[('train', 'penguin')] | ids[('train', 'turtle')]) &
                                        (ids[('valid', 'penguin')] | ids[('valid', 'turtle')])),
    }

    # --- Rozkład klas ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(SPLITS))
    for i, c in enumerate(CLASSES):
        vals = [counts[s][c] for s in SPLITS]
        bars = axes[0].bar(x + (i - 0.5) * 0.38, vals, 0.38, label=c, color=CLASS_COLORS[c])
        totals = [sum(counts[s].values()) for s in SPLITS]
        axes[0].bar_label(bars, labels=[f'{v}\n({v / t:.0%})' for v, t in zip(vals, totals)], fontsize=8)
    axes[0].set_xticks(x, [f'{s} (N={sum(counts[s].values())})' for s in SPLITS])
    axes[0].set_ylabel('Liczba obrazów')
    axes[0].set_ylim(0, max(max(v.values()) for v in counts.values()) * 1.25)
    axes[0].set_title('Liczebność klas w podziałach')
    axes[0].legend()

    lb = {c: [sum(1 for r in good if r['label'] == c and r['letterbox'] == f) for f in (False, True)] for c in CLASSES}
    for i, c in enumerate(CLASSES):
        bars = axes[1].bar([i - 0.19, i + 0.19], lb[c], 0.38, color=[CLASS_COLORS[c]] * 2,
                           hatch=['', '//'], edgecolor='black', linewidth=0.5)
        axes[1].bar_label(bars, labels=[f'{v}\n({v / sum(lb[c]):.0%})' for v in lb[c]], fontsize=8)
    axes[1].set_xticks([-0.19, 0.19, 0.81, 1.19], ['penguin\nbez pasków', 'penguin\nletterbox',
                                                    'turtle\nbez pasków', 'turtle\nletterbox'], fontsize=8)
    axes[1].set_ylabel('Liczba obrazów')
    axes[1].set_ylim(0, max(max(v) for v in lb.values()) * 1.25)
    axes[1].set_title('Obrazy z paskami letterbox (podgrupa wg sposobu przetworzenia)')
    plt.tight_layout()
    save(fig, '01_rozklad_klas.png')
    report['letterbox'] = {c: {'without': lb[c][0], 'with': lb[c][1], 'share': lb[c][1] / sum(lb[c])} for c in CLASSES}
    report['letterbox_chi2_p'] = float(stats.chi2_contingency(np.array([lb[c] for c in CLASSES]))[1])
    def bar_orientation(r):
        if not r['letterbox']:
            return 'brak'
        return 'poziome (góra/dół)' if r['pad_top'] + r['pad_bottom'] >= r['pad_left'] + r['pad_right'] else 'pionowe (lewo/prawo)'
    report['letterbox_orientation'] = {c: dict(Counter(bar_orientation(r) for r in good if r['label'] == c))
                                       for c in CLASSES}
    lb_colors = Counter(tuple(r['pad_color']) if r['pad_color'] else None for r in good if r['letterbox'])
    report['letterbox_colors'] = {str(k): v for k, v in lb_colors.most_common(5)}
    report['content_aspect'] = {c: {'median': float(np.median([r['aspect_content'] for r in good if r['label'] == c])),
                                    'min': float(min(r['aspect_content'] for r in good if r['label'] == c)),
                                    'max': float(max(r['aspect_content'] for r in good if r['label'] == c))}
                                for c in CLASSES}

    # --- Przykłady losowe ---
    rng = random.Random(SEED)
    sample = []
    for c in CLASSES:
        pool = [r for r in good if r['label'] == c and r['split'] == 'train']
        sample += [(r, f"{c} | {r['file']}") for r in rng.sample(pool, 6)]
    image_grid(sample, '02_przyklady.png', ncols=6, title='Losowe przykłady ze zbioru treningowego (seed 42)')

    letterboxed = [r for r in good if r['letterbox']]
    lb_sample = rng.sample(letterboxed, min(6, len(letterboxed)))
    image_grid([(r, f"{r['label']} | {r['file']}\npaski: {r['pad_frac']:.0%} pow.") for r in lb_sample],
               '03_letterbox_przyklady.png', ncols=6, title='Przykłady obrazów z paskami (letterbox)')

    print("2/6 Statystyki obrazów...")
    feature_names = [('brightness', 'Jasność (średnia L, 0-255)'), ('contrast', 'Kontrast (odch. std. L)'),
                     ('saturation', 'Nasycenie (średnie S, 0-1)'), ('sharpness', 'Ostrość (wariancja Laplasjanu)'),
                     ('white_frac', 'Udział pikseli białych (>200)'), ('file_size_kb', 'Rozmiar pliku [KB]')]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    stat_rows = []
    for ax, (key, label) in zip(axes.flat, feature_names):
        data = [[r[key] for r in good if r['label'] == c] for c in CLASSES]
        bp = ax.boxplot(data, tick_labels=CLASSES, patch_artist=True, showfliers=True,
                        flierprops={'markersize': 3})
        for patch, c in zip(bp['boxes'], CLASSES):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_alpha(0.55)
        ax.set_title(label, fontsize=10)
        if key == 'sharpness':
            ax.set_yscale('log')
        p = stats.mannwhitneyu(data[0], data[1]).pvalue
        ax.text(0.02, 0.97, f'Mann-Whitney p = {p:.1e}', transform=ax.transAxes, fontsize=8, va='top')
        stat_rows.append({'feature': key, 'median_penguin': float(np.median(data[0])),
                          'median_turtle': float(np.median(data[1])), 'mannwhitney_p': float(p)})
    plt.suptitle('Statystyki obrazów wg klasy (liczone bez pasków letterbox, train + valid)', fontsize=12)
    plt.tight_layout()
    save(fig, '04_statystyki_obrazow.png')
    report['image_stats'] = stat_rows

    # Rozkład odcieni (hue) - charakter tła
    fig, ax = plt.subplots(figsize=(10, 3.6))
    centers = (np.arange(18) + 0.5) * 360 / 18
    for c in CLASSES:
        h = np.sum([r['hue_hist'] for r in good if r['label'] == c], axis=0).astype(float)
        ax.plot(centers, h / h.sum(), marker='o', color=CLASS_COLORS[c], label=c)
    for name, deg in (('czerwony', 0), ('żółty', 60), ('zielony', 120), ('cyjan', 180), ('niebieski', 240),
                      ('magenta', 300)):
        ax.axvline(deg, color='gray', alpha=0.25)
        ax.text(deg + 2, ax.get_ylim()[1] * 0.92, name, fontsize=8, color='gray')
    ax.set_xlabel('Odcień (hue) [stopnie]')
    ax.set_ylabel('Udział pikseli kolorowych')
    ax.set_title('Rozkład odcieni pikseli nasyconych (S > 0.2, V > 0.2) wg klasy')
    ax.legend()
    plt.tight_layout()
    save(fig, '05_rozklad_odcieni.png')

    # Obserwacje skrajne w statystykach (|z| > 3 w obrębie klasy)
    extreme = []
    for key, _ in feature_names[:5]:
        for c in CLASSES:
            sub = [r for r in good if r['label'] == c]
            vals = np.array([r[key] for r in sub])
            vals_t = np.log(vals) if key == 'sharpness' else vals
            z = (vals_t - vals_t.mean()) / vals_t.std()
            extreme += [{'id': r['id'], 'feature': key, 'value': float(r[key]), 'z': float(zz)}
                        for r, zz in zip(sub, z) if abs(zz) > 3]
    report['stat_extremes'] = extreme

    print("3/6 Duplikaty...")
    md5_groups = defaultdict(list)
    for r in good:
        md5_groups[r['md5']].append(r['id'])
    exact = [g for g in md5_groups.values() if len(g) > 1]
    hashes = np.array([r['dhash'] for r in good], dtype=np.uint64)
    xor = hashes[:, None] ^ hashes[None, :]
    hamming = np.zeros(xor.shape, dtype=np.int64)
    for shift in range(64):
        hamming += ((xor >> np.uint64(shift)) & np.uint64(1)).astype(np.int64)

    print("4/6 Embeddingi ResNet-18 (ImageNet)...")
    emb = compute_embeddings(good)
    emb_n = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = emb_n @ emb_n.T
    np.fill_diagonal(sim, -1)

    # Reguła: wysokie podobieństwo embeddingów albo zgodny dHash potwierdzony embeddingiem.
    # Sam dHash daje fałszywe alarmy na obrazach o małej teksturze (np. jednolity śnieg lub woda).
    near, rejected = [], []
    for i in range(len(good)):
        for j in range(i + 1, len(good)):
            dh, cs = int(hamming[i, j]), float(sim[i, j])
            pair = {'a': good[i]['id'], 'b': good[j]['id'], 'dhash_dist': dh, 'cos_sim': cs,
                    'cross_split': good[i]['split'] != good[j]['split'],
                    'cross_label': good[i]['label'] != good[j]['label'], 'i': i, 'j': j}
            if cs >= EMB_DUP_SIM or (dh <= DHASH_MAX_DIST and cs >= EMB_DUP_SIM_WITH_DHASH):
                near.append(pair)
            elif dh <= DHASH_MAX_DIST:
                rejected.append(pair)
    near.sort(key=lambda d: -d['cos_sim'])
    rejected.sort(key=lambda d: d['dhash_dist'])

    parent = list(range(len(good)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for d in near:
        parent[find(d['i'])] = find(d['j'])
    groups = defaultdict(set)
    for d in near:
        for k in (d['i'], d['j']):
            groups[find(k)].add(k)
    dup_groups = sorted((sorted(g) for g in groups.values()), key=len, reverse=True)
    dup_members = sorted({k for g in dup_groups for k in g})
    leaked_valid = sorted({good[k]['id'] for d in near if d['cross_split'] for k in (d['i'], d['j'])
                           if good[k]['split'] == 'valid'})
    strip = lambda d: {k: v for k, v in d.items() if k not in ('i', 'j')}
    report['duplicates'] = {
        'exact_md5_groups': exact,
        'near_pairs': [strip(d) for d in near],
        'rejected_dhash_only': [strip(d) for d in rejected],
        'groups': [[good[k]['id'] for k in g] for g in dup_groups],
        'images_in_groups': len(dup_members),
        'images_in_groups_per_class': dict(Counter(good[k]['label'] for k in dup_members)),
        'redundant_copies': sum(len(g) - 1 for g in dup_groups),
        'leaked_valid': leaked_valid,
        'cross_label_pairs': sum(d['cross_label'] for d in near),
    }

    def pair_items(pairs, with_tag=True):
        items = []
        for d in pairs:
            tag = ('TRAIN-VALID' if d['cross_split'] else '') if with_tag else ''
            items.append((good[d['i']], f"{good[d['i']]['id']}\ncos={d['cos_sim']:.3f} dHash={d['dhash_dist']}"))
            items.append((good[d['j']], f"{good[d['j']]['id']}\n{tag}"))
        return items

    image_grid(pair_items([d for d in near if d['cross_split']]), '06a_duplikaty_train_valid.png', ncols=4,
               title='Bliskie duplikaty między zbiorem treningowym a walidacyjnym (przeciek danych)')
    image_grid(pair_items([d for d in near if not d['cross_split']][:8]), '06b_duplikaty_train.png', ncols=4,
               title='Najbliższe duplikaty wewnątrz zbioru treningowego (8 par o najwyższym cos)')
    image_grid(pair_items(rejected[:4], with_tag=False), '06c_dhash_odrzucone.png', ncols=4,
               title='Kandydaci tylko z dHash odrzuceni po weryfikacji (różne zdjęcia)')

    print("5/6 Wymiarowość, t-SNE, UMAP...")
    labels = np.array([CLASSES.index(r['label']) for r in good])
    pca_full = PCA(random_state=SEED).fit(emb_n)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    report['dimensionality'] = {
        'input_values_per_sample': 3 * 640 * 640, 'input_values_224': 3 * 224 * 224, 'embedding_dim': emb.shape[1],
        'pca_components_90': int(np.searchsorted(cum, 0.90) + 1), 'pca_components_95': int(np.searchsorted(cum, 0.95) + 1),
        'pca_var_2d': float(cum[1]),
    }
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(np.arange(1, len(cum) + 1), cum, linewidth=2)
    for thr in (0.9, 0.95):
        k = int(np.searchsorted(cum, thr) + 1)
        ax.axhline(thr, color='gray', linestyle='--', linewidth=0.8)
        ax.annotate(f'{thr:.0%}: {k} składowych', (k, thr), textcoords='offset points', xytext=(8, -12), fontsize=8)
    ax.set_xlabel('Liczba składowych PCA')
    ax.set_ylabel('Skumulowana wariancja wyjaśniona')
    ax.set_title('PCA embeddingów ResNet-18 (512 wymiarów)')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save(fig, '07_pca_wariancja.png')

    # Separowalność klas liczona w pełnej przestrzeni 512D (nie na mapie 2D)
    nn_idx = np.argsort(-sim, axis=1)[:, :KNN_K]
    nn_other = (labels[nn_idx] != labels[:, None]).mean(axis=1)
    knn_pred = (labels[nn_idx[:, :5]].mean(axis=1) > 0.5).astype(int)
    report['separability'] = {
        'knn5_loo_accuracy': float((knn_pred == labels).mean()),
        'silhouette_cosine_512d': float(silhouette_score(emb_n, labels, metric='cosine')),
    }

    # Ryzyko "skrótów": jak dobrze klasę przewidują cechy niezwiązane z wyglądem zwierzęcia
    geo = np.array([[(r['pad_top'] + r['pad_bottom']) / r['height'], (r['pad_left'] + r['pad_right']) / r['width'],
                     float(r['letterbox']), np.log(r['aspect_content'])] for r in good])
    pix = np.array([[r['brightness'], r['contrast'], r['saturation'], np.log(r['sharpness'] + 1), r['white_frac'],
                     r['file_size_kb'], r['mean_r'], r['mean_g'], r['mean_b']] for r in good])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    shortcut_sets = [
        ('Paski letterbox i proporcje\n(drzewo, głęb. 3)', DecisionTreeClassifier(max_depth=3, random_state=SEED), geo),
        ('Statystyki pikseli\n(regresja logistyczna)', lr(), pix),
        ('Paski + statystyki\n(regresja logistyczna)', lr(), np.hstack([geo, pix])),
        ('Embedding ResNet-18\n(regresja logistyczna)', lr(), emb_n),
    ]
    shortcut = []
    for name, model, X in shortcut_sets:
        scores = cross_val_score(model, X, labels, cv=cv, scoring='accuracy')
        shortcut.append({'features': name.replace('\n', ' '), 'acc_mean': float(scores.mean()), 'acc_std': float(scores.std())})
    tree = DecisionTreeClassifier(max_depth=2, random_state=SEED).fit(geo, labels)
    report['shortcut_classifiers'] = shortcut
    report['shortcut_tree_rules'] = export_text(tree, feature_names=['pasek_gora_dol', 'pasek_lewo_prawo',
                                                                      'letterbox', 'log_proporcje_tresci'],
                                                class_names=list(CLASSES))

    fig, ax = plt.subplots(figsize=(9, 3.8))
    names = [n for n, _, _ in shortcut_sets]
    bars = ax.bar(names, [s['acc_mean'] for s in shortcut], yerr=[s['acc_std'] for s in shortcut], capsize=4,
                  color=['tab:orange', 'tab:orange', 'tab:orange', 'tab:purple'], alpha=0.8)
    ax.bar_label(bars, labels=[f"{s['acc_mean']:.1%}" for s in shortcut], padding=3, fontsize=9)
    ax.axhline(0.5, color='gray', linestyle='--', linewidth=1)
    ax.text(3.45, 0.51, 'losowo', fontsize=8, color='gray', ha='right')
    ax.set_ylim(0, 1.08)
    ax.set_ylabel('Accuracy (5-krotna walidacja krzyżowa)')
    ax.set_title('Ile o klasie mówią cechy niezwiązane ze zwierzęciem (pomarańczowe) vs embedding (fioletowe)')
    ax.tick_params(axis='x', labelsize=8)
    plt.tight_layout()
    save(fig, '14_skroty_klasyfikatory.png')

    pca50 = PCA(n_components=50, random_state=SEED).fit_transform(emb_n)
    perplexities = (5, 15, 30, 50)
    tsne_maps = {}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    for ax, perp in zip(axes, perplexities):
        xy = TSNE(n_components=2, perplexity=perp, init='pca', learning_rate='auto', random_state=SEED).fit_transform(pca50)
        tsne_maps[perp] = xy
        scatter_by_label(ax, xy, good, f't-SNE, perplexity = {perp}')
    axes[0].legend(fontsize=7, loc='best')
    fig.suptitle('t-SNE embeddingów ResNet-18 (PCA 50D -> 2D, init = PCA, seed 42)', fontsize=12)
    plt.tight_layout()
    save(fig, '08_tsne.png')

    umap_params = [(5, 0.1), (15, 0.1), (50, 0.1), (15, 0.5)]
    umap_maps = {}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6))
    for ax, (nn_, md) in zip(axes, umap_params):
        xy = umap.UMAP(n_neighbors=nn_, min_dist=md, metric='cosine', random_state=SEED).fit_transform(emb_n)
        umap_maps[(nn_, md)] = xy
        scatter_by_label(ax, xy, good, f'UMAP, n_neighbors = {nn_}, min_dist = {md}')
    axes[0].legend(fontsize=7, loc='best')
    fig.suptitle('UMAP embeddingów ResNet-18 (metryka kosinusowa, seed 42)', fontsize=12)
    plt.tight_layout()
    save(fig, '09_umap.png')

    # Ta sama mapa t-SNE kolorowana cechami niezwiązanymi z klasą (co jeszcze kodują skupiska?)
    xy = tsne_maps[30]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, key, title in ((axes[0], 'brightness', 'Jasność'), (axes[1], 'white_frac', 'Udział pikseli białych')):
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=[r[key] for r in good], cmap='viridis', s=14)
        plt.colorbar(sc, ax=ax, fraction=0.046)
        ax.set_title(f't-SNE (perplexity 30) - kolor: {title}', fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    lb_mask = np.array([r['letterbox'] for r in good])
    axes[2].scatter(xy[~lb_mask, 0], xy[~lb_mask, 1], s=12, c='lightgray', label='bez pasków')
    for c in CLASSES:
        m = lb_mask & (labels == CLASSES.index(c))
        axes[2].scatter(xy[m, 0], xy[m, 1], s=22, c=CLASS_COLORS[c], edgecolors='black', linewidths=0.4,
                        label=f'letterbox ({c})')
    axes[2].set_title('t-SNE (perplexity 30) - obrazy z paskami', fontsize=10)
    axes[2].legend(fontsize=7)
    axes[2].set_xticks([])
    axes[2].set_yticks([])
    plt.tight_layout()
    save(fig, '10_tsne_cechy.png')

    print("6/6 Obserwacje odstające i podejrzane etykiety...")
    lof_score = np.zeros(len(good))
    for c in range(len(CLASSES)):
        idx = np.flatnonzero(labels == c)
        lof = LocalOutlierFactor(n_neighbors=20, metric='cosine').fit(emb_n[idx])
        lof_score[idx] = -lof.negative_outlier_factor_
    iso = IsolationForest(n_estimators=300, random_state=SEED).fit(emb_n)
    iso_score = -iso.score_samples(emb_n)
    iso_flag = iso.predict(emb_n) == -1
    iso_rank = stats.rankdata(-iso_score)

    order = np.argsort(-lof_score)[:TOP_OUTLIERS]
    outliers = [{'id': good[i]['id'], 'lof_in_class': float(lof_score[i]), 'iforest_rank': int(iso_rank[i]),
                 'iforest_flag': bool(iso_flag[i]), 'knn_other_frac': float(nn_other[i]),
                 'letterbox': bool(good[i]['letterbox'])} for i in order]
    report['outliers'] = {'lof_flagged_gt_1_5': int((lof_score > 1.5).sum()),
                          'iforest_flagged': int(iso_flag.sum()), 'top': outliers}
    image_grid([(good[i], f"{good[i]['id'].replace('/', ' / ', 1)}\nLOF={lof_score[i]:.2f} IF#{int(iso_rank[i])}")
                for i in order], '11_outliery.png', ncols=6,
               title=f'Top {TOP_OUTLIERS} obserwacji odstających w obrębie klasy (LOF, embeddingi ResNet-18)')

    suspects = np.flatnonzero(nn_other >= SUSPECT_FRAC)
    suspects = suspects[np.argsort(-nn_other[suspects])]
    report['label_suspects'] = [{'id': good[i]['id'], 'knn_other_frac': float(nn_other[i]),
                                 'lof_in_class': float(lof_score[i])} for i in suspects]
    image_grid([(good[i], f"{good[i]['id'].replace('/', ' / ', 1)}\n{nn_other[i]:.0%} sąsiadów z innej klasy")
                for i in suspects], '12_podejrzane_etykiety.png', ncols=6,
               title=f'Próbki, których >= {SUSPECT_FRAC:.0%} z {KNN_K} najbliższych sąsiadów ma inną etykietę')
    report['knn_other_frac_dist'] = {f'>={t}': int((nn_other >= t).sum()) for t in (0.3, 0.5, 0.7, 0.9)}

    # Punkty odstające i podejrzane etykiety zaznaczone na mapie UMAP
    xy = umap_maps[(15, 0.1)]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    scatter_by_label(ax, xy, good, 'UMAP (n_neighbors=15, min_dist=0.1): oznaczone próbki do weryfikacji', s=12)
    ax.scatter(xy[order, 0], xy[order, 1], s=110, facecolors='none', edgecolors='red', linewidths=1.2,
               label='top LOF (outlier w klasie)')
    if len(suspects):
        ax.scatter(xy[suspects, 0], xy[suspects, 1], s=170, marker='s', facecolors='none', edgecolors='black',
                   linewidths=1.2, label='podejrzana etykieta (kNN)')
    if dup_members:
        ax.scatter(xy[dup_members, 0], xy[dup_members, 1], s=40, marker='x', c='darkorange', linewidths=1.2,
                   label='należy do grupy duplikatów')
    ax.legend(fontsize=7, loc='best')
    plt.tight_layout()
    save(fig, '13_umap_oznaczenia.png')

    # Zapis wyników
    fields = ['id', 'split', 'label', 'file', 'readable', 'format', 'mode', 'width', 'height', 'file_size_kb',
              'letterbox', 'pad_frac', 'pad_top', 'pad_bottom', 'pad_left', 'pad_right', 'aspect_content',
              'brightness', 'contrast', 'saturation', 'sharpness', 'white_frac', 'mean_r', 'mean_g', 'mean_b',
              'md5', 'dhash']
    with open(OUT_DIR / 'eda_obrazy.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(fields + ['lof_in_class', 'iforest_score', 'knn_other_frac'])
        for i, r in enumerate(good):
            writer.writerow([r.get(k) for k in fields] + [lof_score[i], iso_score[i], nn_other[i]])
    with open(OUT_DIR / 'eda_wyniki.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    print(f"\nGotowe w {time.perf_counter() - t0:.0f} s. Wyniki: {OUT_DIR}")
    print(json.dumps({k: report[k] for k in ('counts', 'id_overlap', 'letterbox', 'letterbox_chi2_p',
                                             'letterbox_orientation', 'content_aspect', 'dimensionality',
                                             'separability', 'shortcut_classifiers', 'knn_other_frac_dist')},
                     ensure_ascii=False, indent=1, default=str))
    print(report['shortcut_tree_rules'])
    dup = report['duplicates']
    print("Duplikaty MD5:", exact)
    print(f"Bliskie duplikaty: {len(dup['near_pairs'])} par, {len(dup['groups'])} grup, "
          f"{dup['images_in_groups']} obrazów {dup['images_in_groups_per_class']}, nadmiarowe kopie: "
          f"{dup['redundant_copies']}, odrzucone (tylko dHash): {len(dup['rejected_dhash_only'])}")
    print("Grupy:", json.dumps(dup['groups'], ensure_ascii=False))
    print("Przeciek do valid:", dup['leaked_valid'])
    print("Skrajne statystyki:", json.dumps(extreme, ensure_ascii=False))
    print("Top outliery:", json.dumps(outliers, ensure_ascii=False, indent=1))
    print("Podejrzane etykiety:", json.dumps(report['label_suspects'], ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
