# Klasyfikator obrazów: Pingwin vs Żółw (EfficientNetV2-B0)

Projekt z przedmiotu **Sieci neuronowe i uczenie głębokie** — binarna klasyfikacja obrazów zwierząt (`penguin` vs `turtle`) z modelem głównym **EfficientNetV2-B0** (`tf_efficientnetv2_b0`), analizą EDA i XAI (Grad-CAM, Integrated Gradients) oraz aplikacją webową (**FastAPI + React/Vite + ONNX Runtime**).

## Wymagania

- Python 3.13 (zalecane środowisko wirtualne `.venv`)
- Node.js 20+ / npm (opcjonalnie — tylko do przebudowania frontendu React; gotowy build znajduje się w `frontend/dist/`)

## Instalacja zależności

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Uruchomienie aplikacji webowej

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

Po uruchomieniu aplikacja jest dostępna w przeglądarce pod adresem:
- **Interfejs webowy:** http://127.0.0.1:8000
- **Dokumentacja REST API (Swagger):** http://127.0.0.1:8000/docs

### Tryb deweloperski frontendu (opcjonalnie)
```powershell
cd frontend
npm install
npm run dev
```

## Pozostałe komendy

```powershell
# Analiza EDA
.\.venv\Scripts\python.exe eda.py

# Trening i ewaluacja modeli (EfficientNetV2-B0, ResNet-18, SmallCNN)
.\.venv\Scripts\python.exe sniug_projekt.py

# Analiza XAI (Grad-CAM, Integrated Gradients, Deletion test)
.\.venv\Scripts\python.exe -u sniug_xai.py

# Ponowny eksport modelu EfficientNetV2-B0 do ONNX i weryfikacja
.\.venv\Scripts\python.exe scripts\export_onnx.py

# Testy automatyczne API i zgodności ONNX vs PyTorch
.\.venv\Scripts\pytest.exe -v

# Benchmark wydajności inferencji (ONNX Runtime vs PyTorch)
.\.venv\Scripts\python.exe scripts\benchmark_inference.py
```

## Struktura katalogów

```text
├── app/                   # Backend FastAPI (API, walidacja, inferencja ONNX, Grad-CAM)
├── frontend/              # Frontend React + Vite (src/ oraz gotowy build dist/)
├── models/                # Wagi modeli (.pth), model ONNX (.onnx) i inference_config.json
├── dane/                  # Zbiór danych (train/, valid/, test/, podzial.json)
├── scripts/               # Eksport ONNX i benchmark inferencji
├── tests/                 # Testy automatyczne (pytest)
├── eda.py                 # Analiza eksploracyjna danych (EDA)
├── sniug_projekt.py       # Trening i porównanie modeli
├── sniug_xai.py           # Wyjaśnialność (XAI)
├── SNiUG_Projekt.ipynb    # Wersja notebookowa
├── requirements.txt       # Zależności Python
└── pytest.ini             # Konfiguracja pytest
```
