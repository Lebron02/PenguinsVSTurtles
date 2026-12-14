export async function fetchHealth() {
  const res = await fetch('/api/health');
  if (!res.ok) {
    throw new Error('Backend API jest niedostępny.');
  }
  return res.json();
}

export async function fetchModelInfo() {
  const res = await fetch('/api/model-info');
  if (!res.ok) {
    throw new Error('Nie udało się pobrać informacji o modelu.');
  }
  return res.json();
}

export async function predictImage(file, includeGradcam) {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('include_gradcam', includeGradcam ? 'true' : 'false');

  const res = await fetch('/api/predict', {
    method: 'POST',
    body: formData,
  });

  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail =
      typeof payload.detail === 'string'
        ? payload.detail
        : 'Wystąpił błąd podczas wykonywania predykcji.';
    throw new Error(detail);
  }
  return payload;
}
