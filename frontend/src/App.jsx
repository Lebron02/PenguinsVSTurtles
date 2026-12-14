import React, { useCallback, useEffect, useRef, useState } from 'react';
import { fetchHealth, fetchModelInfo, predictImage } from './api.js';

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_EXT = /\.(jpe?g|png)$/i;
const ALLOWED_MIME = new Set(['image/jpeg', 'image/jpg', 'image/png', '']);

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatPercent(value) {
  return `${(value * 100).toFixed(2)}%`;
}

export default function App() {
  const fileInputRef = useRef(null);

  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [previewDims, setPreviewDims] = useState(null);

  const [includeGradcam, setIncludeGradcam] = useState(true);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);

  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);

  useEffect(() => {
    Promise.allSettled([fetchHealth(), fetchModelInfo()]).then(
      ([healthRes, infoRes]) => {
        if (healthRes.status === 'fulfilled') setHealth(healthRes.value);
        if (infoRes.status === 'fulfilled') setModelInfo(infoRes.value);
      },
    );
  }, []);

  const clearSelection = useCallback(() => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setPreviewDims(null);
    setResult(null);
    setError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  }, []);

  const acceptFile = useCallback((file) => {
    if (!file) return;
    setError(null);
    setResult(null);

    if (!ALLOWED_EXT.test(file.name) && !ALLOWED_MIME.has(file.type)) {
      setError(
        `Nieobsługiwany format pliku „${file.name}”. Prześlij obraz w formacie JPG lub PNG.`,
      );
      return;
    }

    if (file.size === 0) {
      setError('Wybrany plik jest pusty (0 B). Wybierz poprawny obraz JPG lub PNG.');
      return;
    }

    if (file.size > MAX_FILE_BYTES) {
      setError(
        `Plik jest zbyt duży (${formatBytes(file.size)}). Maksymalny dopuszczalny rozmiar to 10 MB.`,
      );
      return;
    }

    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = reader.result;
      setSelectedFile(file);
      setPreviewUrl(dataUrl);

      const probe = new Image();
      probe.onload = () => {
        setPreviewDims({ width: probe.naturalWidth, height: probe.naturalHeight });
      };
      probe.onerror = () => {
        setPreviewDims(null);
      };
      probe.src = dataUrl;
    };
    reader.readAsDataURL(file);
  }, []);

  // Obsługa wklejania obrazu ze schowka (Ctrl+V)
  useEffect(() => {
    const onPaste = (event) => {
      const items = event.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          const blob = item.getAsFile();
          if (blob) {
            const ext = item.type === 'image/png' ? 'png' : 'jpg';
            const pastedFile = new File([blob], `schowek.${ext}`, { type: item.type });
            acceptFile(pastedFile);
            break;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [acceptFile]);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      acceptFile(file);
    }
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      acceptFile(file);
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) {
      setError('Najpierw wybierz obraz JPG lub PNG do klasyfikacji.');
      return;
    }

    setIsLoading(true);
    setError(null);
    try {
      const prediction = await predictImage(selectedFile, includeGradcam);
      setResult(prediction);
      setHistory((prev) => [
        {
          id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
          previewUrl,
          filename: selectedFile.name,
          prediction,
          timestamp: new Date().toLocaleTimeString('pl-PL', {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          }),
        },
        ...prev.slice(0, 5),
      ]);
    } catch (err) {
      setResult(null);
      setError(err.message || 'Nie udało się wykonać predykcji.');
    } finally {
      setIsLoading(false);
    }
  };

  const restoreHistoryItem = (item) => {
    setError(null);
    setPreviewUrl(item.previewUrl);
    setResult(item.prediction);
    setPreviewDims({
      width: item.prediction.image_info.original_width,
      height: item.prediction.image_info.original_height,
    });
  };

  const metrics = modelInfo?.metrics || {};
  const onnxVer = modelInfo?.onnx_verification || {};

  return (
    <div className="page-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-badge" aria-hidden="true">
              CV
            </div>
            <div>
              <h1>Klasyfikator Pingwin vs Żółw</h1>
              <p className="subtitle">
                Wizyjna klasyfikacja binarna · EfficientNetV2-B0 w środowisku ONNX Runtime
              </p>
            </div>
          </div>

          <div className="status-group">
            <span className={`status-pill ${health?.model_loaded ? 'online' : 'checking'}`}>
              <span className="status-dot" />
              {health?.model_loaded ? 'Model ONNX gotowy' : 'Łączenie z API…'}
            </span>
            {metrics.test_accuracy != null && (
              <span className="metric-chip">
                Test Acc: <strong>{(metrics.test_accuracy * 100).toFixed(2)}%</strong>
              </span>
            )}
            {metrics.test_roc_auc != null && (
              <span className="metric-chip">
                ROC AUC: <strong>{metrics.test_roc_auc.toFixed(4)}</strong>
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="main-grid">
        {/* LEWA KOLUMNA: DANE WEJŚCIOWE */}
        <section className="card input-card" aria-label="Dane wejściowe">
          <div className="card-header">
            <div>
              <h2>1. Dane wejściowe</h2>
              <p>Prześlij zdjęcie JPG/PNG, przeciągnij je poniżej lub wklej ze schowka (Ctrl+V).</p>
            </div>
            {selectedFile && (
              <button type="button" className="btn-ghost" onClick={clearSelection}>
                Wyczyść
              </button>
            )}
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            onChange={handleFileChange}
            className="sr-only"
            id="image-upload-input"
          />

          {!previewUrl ? (
            <div
              className={`dropzone ${isDragging ? 'dragging' : ''}`}
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
            >
              <div className="dropzone-icon" aria-hidden="true">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
                  <path d="M12 16V4m0 0-4 4m4-4 4 4" strokeLinecap="round" strokeLinejoin="round" />
                  <path
                    d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </div>
              <p className="dropzone-title">Kliknij lub upuść zdjęcie tutaj</p>
              <p className="dropzone-hint">Obsługiwane formaty: JPG, PNG · maks. 10 MB</p>
            </div>
          ) : (
            <div className="preview-box">
              <div className="preview-frame">
                <img src={previewUrl} alt="Podgląd przesłanego obrazu" className="preview-img" />
              </div>
              <div className="preview-meta">
                <div>
                  <span className="meta-label">Plik</span>
                  <span className="meta-value" title={selectedFile?.name}>
                    {selectedFile?.name || result?.image_info?.filename}
                  </span>
                </div>
                <div>
                  <span className="meta-label">Wymiary</span>
                  <span className="meta-value mono">
                    {previewDims ? `${previewDims.width}×${previewDims.height} px` : '—'}
                  </span>
                </div>
                <div>
                  <span className="meta-label">Rozmiar</span>
                  <span className="meta-value mono">
                    {selectedFile
                      ? formatBytes(selectedFile.size)
                      : result?.image_info
                        ? formatBytes(result.image_info.file_size_bytes)
                        : '—'}
                  </span>
                </div>
                <div>
                  <span className="meta-label">Wejście modelu</span>
                  <span className="meta-value mono">224×224 RGB</span>
                </div>
              </div>
              <button
                type="button"
                className="btn-secondary-inline"
                onClick={() => fileInputRef.current?.click()}
              >
                Wybierz inny plik
              </button>
            </div>
          )}

          <div className="controls-footer">
            <label className="toggle-row">
              <input
                type="checkbox"
                checked={includeGradcam}
                onChange={(e) => setIncludeGradcam(e.target.checked)}
              />
              <span>
                <strong>Wyjaśnienie Grad-CAM (XAI)</strong>
                <small>Zaznacza obszary obrazu kluczowe dla decyzji modelu</small>
              </span>
            </label>

            <button
              type="button"
              className="btn-primary"
              onClick={handlePredict}
              disabled={!selectedFile || isLoading}
            >
              {isLoading ? (
                <>
                  <span className="spinner" aria-hidden="true" />
                  Analizowanie obrazu…
                </>
              ) : (
                'Wykonaj predykcję'
              )}
            </button>
          </div>
        </section>

        {/* PRAWA KOLUMNA: WYNIK PREDYKCJI */}
        <section className="card result-card" aria-label="Wynik predykcji">
          <div className="card-header">
            <div>
              <h2>2. Wynik predykcji</h2>
              <p>Klasyfikacja binarna z prawdopodobieństwami obu klas i metrykami inferencji.</p>
            </div>
          </div>

          {error && (
            <div className="alert-error" role="alert">
              <div className="alert-icon" aria-hidden="true">!</div>
              <div className="alert-body">
                <strong>Nieprawidłowe dane lub błąd predykcji</strong>
                <p>{error}</p>
              </div>
              <button
                type="button"
                className="alert-close"
                onClick={() => setError(null)}
                aria-label="Zamknij komunikat"
              >
                ×
              </button>
            </div>
          )}

          {!result && !error && (
            <div className="empty-state">
              <div className="pipeline-steps">
                <div className="step-pill">1. Wybierz JPG/PNG</div>
                <span className="step-arrow">→</span>
                <div className="step-pill">2. Preprocessing 224×224</div>
                <span className="step-arrow">→</span>
                <div className="step-pill">3. EfficientNetV2-B0 (ONNX)</div>
                <span className="step-arrow">→</span>
                <div className="step-pill">4. Wynik i XAI</div>
              </div>
              <p>
                Wgraj własne zdjęcie JPG lub PNG po lewej stronie (albo wklej ze schowka), a następnie
                naciśnij <strong>„Wykonaj predykcję”</strong>.
              </p>
            </div>
          )}

          {result && (
            <div className="result-content">
              <div className={`verdict-banner ${result.predicted_class}`}>
                <div>
                  <span className="verdict-kicker">Przewidywana klasa</span>
                  <div className="verdict-label">{result.predicted_label}</div>
                </div>
                <div className="verdict-confidence">
                  <span className="verdict-kicker">Pewność</span>
                  <div className="verdict-percent mono">{formatPercent(result.confidence)}</div>
                </div>
              </div>

              {result.low_confidence_warning && (
                <div className="alert-warning" role="status">
                  <strong>Niska pewność predykcji:</strong> wynik jest zbliżony do progu decyzyjnego
                  (50%). Obraz może być nietypowy lub niejednoznaczny.
                </div>
              )}

              <div className="prob-section">
                <h3>Rozkład prawdopodobieństw</h3>
                {[
                  { key: 'penguin', label: 'Pingwin (penguin)', value: result.probabilities.penguin },
                  { key: 'turtle', label: 'Żółw (turtle)', value: result.probabilities.turtle },
                ].map((cls) => {
                  const isWinner = result.predicted_class === cls.key;
                  return (
                    <div key={cls.key} className={`prob-row ${isWinner ? 'winner' : ''}`}>
                      <div className="prob-row-top">
                        <span>{cls.label}</span>
                        <span className="mono">{formatPercent(cls.value)}</span>
                      </div>
                      <div className="prob-track">
                        <div
                          className={`prob-fill ${cls.key}`}
                          style={{ width: `${Math.max(cls.value * 100, 1)}%` }}
                        />
                        <div className="prob-threshold" title="Próg decyzyjny 50%" />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="tech-grid">
                <div className="tech-tile">
                  <span className="meta-label">Czas inferencji (ONNX)</span>
                  <span className="tech-value mono">{result.inference_time_ms.toFixed(2)} ms</span>
                </div>
                <div className="tech-tile">
                  <span className="meta-label">Model</span>
                  <span className="tech-value">{result.model_name}</span>
                </div>
                <div className="tech-tile">
                  <span className="meta-label">Środowisko</span>
                  <span className="tech-value">{result.runtime}</span>
                </div>
                <div className="tech-tile">
                  <span className="meta-label">Logit (turtle)</span>
                  <span className="tech-value mono">{result.logit.toFixed(4)}</span>
                </div>
              </div>

              {result.gradcam_overlay && (
                <div className="xai-section">
                  <div className="xai-header">
                    <h3>Mapa uwagi Grad-CAM (wyjaśnienie dla klasy: {result.gradcam_target_label})</h3>
                    {result.gradcam_time_ms != null && (
                      <span className="mono xai-time">{result.gradcam_time_ms.toFixed(0)} ms</span>
                    )}
                  </div>
                  <div className="xai-grid">
                    <figure className="xai-figure">
                      <img src={previewUrl} alt="Obraz wejściowy 224x224" />
                      <figcaption>Obraz wejściowy (224×224)</figcaption>
                    </figure>
                    <figure className="xai-figure">
                      <img src={result.gradcam_overlay} alt="Nakładka Grad-CAM" />
                      <figcaption>Grad-CAM (warstwa conv_head)</figcaption>
                    </figure>
                  </div>
                  <div className="xai-legend">
                    <span>Niski wpływ</span>
                    <div className="legend-bar" />
                    <span>Wysoki wpływ na decyzję</span>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      </main>

      {history.length > 0 && (
        <section className="card history-card" aria-label="Historia predykcji">
          <div className="card-header">
            <h2>Historia predykcji w bieżącej sesji</h2>
            <button type="button" className="btn-ghost" onClick={() => setHistory([])}>
              Wyczyść historię
            </button>
          </div>
          <div className="history-strip">
            {history.map((item) => (
              <button
                key={item.id}
                type="button"
                className="history-item"
                onClick={() => restoreHistoryItem(item)}
              >
                <img src={item.previewUrl} alt={item.filename} />
                <div className="history-meta">
                  <span className={`history-tag ${item.prediction.predicted_class}`}>
                    {item.prediction.predicted_label} · {formatPercent(item.prediction.confidence)}
                  </span>
                  <span className="history-file">{item.filename}</span>
                  <span className="history-time mono">
                    {item.timestamp} · {item.prediction.inference_time_ms.toFixed(1)} ms
                  </span>
                </div>
              </button>
            ))}
          </div>
        </section>
      )}

      <footer className="footer">
        <div className="footer-inner">
          <span>
            Model: <strong>EfficientNetV2-B0</strong> (224×224, normalizacja ImageNet)
            {onnxVer.agreement_numpy_preproc != null &&
              ` · Zgodność ONNX vs PyTorch: ${(onnxVer.agreement_numpy_preproc * 100).toFixed(0)}% (max ΔP = ${onnxVer.max_abs_prob_diff_numpy_preproc.toExponential(2)})`}
          </span>
          <a href="/docs" target="_blank" rel="noreferrer">
            Dokumentacja REST API (/docs) ↗
          </a>
        </div>
      </footer>
    </div>
  );
}
