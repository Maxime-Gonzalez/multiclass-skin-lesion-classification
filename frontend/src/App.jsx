import { useCallback, useEffect, useRef, useState } from "react";
import { getModels, getSampleFile, getSamples, predict } from "./api.js";
import { ALLOWED_TYPES, MAX_MB, MODEL_INFO } from "./constants.js";

const pct = (p) => `${(p * 100).toFixed(1)} %`;

export default function App() {
  const [models, setModels] = useState(null); // [{id, name, available}] or null while loading
  const [samples, setSamples] = useState([]);
  const [modelId, setModelId] = useState("resnet50");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragging, setDragging] = useState(false);
  const requestId = useRef(0);
  const inputRef = useRef(null);

  // initial data: which checkpoints exist, which samples are available
  useEffect(() => {
    getModels()
      .then((m) => {
        setModels(m);
        const firstOk = m.find((x) => x.available);
        if (firstOk && !m.find((x) => x.id === "resnet50" && x.available)) setModelId(firstOk.id);
      })
      .catch((e) => {
        setModels([]);
        setError(e.message);
      });
    getSamples().then(setSamples).catch(() => setSamples([]));
  }, []);

  // preview URL lifecycle
  useEffect(() => {
    if (!file) return setPreviewUrl(null);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const run = useCallback(async (f, m, target = null) => {
    const id = ++requestId.current;
    setLoading(true);
    setError(null);
    try {
      const data = await predict(f, m, target);
      if (id === requestId.current) setResult(data);
    } catch (e) {
      if (id === requestId.current) {
        setResult(null);
        setError(e.message);
      }
    } finally {
      if (id === requestId.current) setLoading(false);
    }
  }, []);

  // analyse automatically when the image or the model changes
  useEffect(() => {
    if (file && models) run(file, modelId);
  }, [file, modelId, models, run]);

  const chooseFile = (f) => {
    if (!f) return;
    if (!ALLOWED_TYPES.includes(f.type)) {
      setError("Unsupported file type. Please choose a JPG, PNG or WEBP image.");
      return;
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setError(`The file is too large (maximum ${MAX_MB} MB).`);
      return;
    }
    if (f.size === 0) {
      setError("The file is empty.");
      return;
    }
    setError(null);
    setResult(null);
    setFile(f);
  };

  const chooseSample = async (name) => {
    try {
      chooseFile(await getSampleFile(name));
    } catch (e) {
      setError(e.message);
    }
  };

  const clearAll = () => {
    requestId.current++;
    setFile(null);
    setResult(null);
    setError(null);
    setLoading(false);
    if (inputRef.current) inputRef.current.value = "";
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    chooseFile(e.dataTransfer.files?.[0]);
  };

  const sorted = result ? [...result.probabilities].sort((a, b) => b.prob - a.prob) : [];
  const lowConfidence = result && result.confidence < 0.5;
  const modelAvailable = (id) => !models || models.length === 0 || models.find((m) => m.id === id)?.available;

  return (
    <div className="page">
      <header>
        <h1>Skin lesion classifier</h1>
        <p className="sub">HAM10000 · 7 classes · prediction with Grad-CAM explanation</p>
      </header>

      <div className="notice" role="note">
        Educational research prototype. It is <strong>not a medical device</strong> and must not be used to diagnose
        or to decide on treatment. See a dermatologist for any skin concern.
      </div>

      <div className="layout">
        {/* ------------------------------------------------ left: inputs */}
        <section className="panel">
          <h2>1. Choose a model</h2>
          <div className="models" role="radiogroup" aria-label="Model">
            {Object.entries(MODEL_INFO).map(([id, info]) => {
              const ok = modelAvailable(id);
              return (
                <label key={id} className={`model ${modelId === id ? "selected" : ""} ${ok ? "" : "disabled"}`}>
                  <input
                    type="radio"
                    name="model"
                    value={id}
                    checked={modelId === id}
                    disabled={!ok}
                    onChange={() => setModelId(id)}
                  />
                  <span className="model-name">{info.name}</span>
                  <span className="model-meta">
                    {info.type} · {info.params}
                  </span>
                  <span className="model-meta">
                    test macro-F1 {info.macroF1.toFixed(3)} · melanoma recall {info.melRecall.toFixed(3)}
                  </span>
                  {!ok && <span className="model-missing">checkpoint not found</span>}
                </label>
              );
            })}
          </div>

          <h2>2. Upload an image</h2>
          <div
            className={`drop ${dragging ? "dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            onClick={() => inputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && inputRef.current?.click()}
          >
            {previewUrl ? (
              <img src={previewUrl} alt="Selected lesion" className="preview" />
            ) : (
              <p>
                Drop a dermoscopic image here
                <br />
                or <u>click to browse</u> (JPG, PNG, WEBP, max {MAX_MB} MB)
              </p>
            )}
            <input
              ref={inputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              hidden
              onChange={(e) => chooseFile(e.target.files?.[0])}
            />
          </div>

          {samples.length > 0 && (
            <>
              <p className="label">Or select a sample</p>
              <div className="samples">
                {samples.map((s) => (
                  <button key={s} type="button" className="sample" onClick={() => chooseSample(s)} title={s}>
                    <img src={`/api/samples/${encodeURIComponent(s)}`} alt={s} loading="lazy" />
                  </button>
                ))}
              </div>
            </>
          )}

          {file && (
            <button type="button" className="secondary" onClick={clearAll}>
              Clear image
            </button>
          )}

          <p className="hint">
            Preprocessing (same as validation/test in training): resize to 224×224, ImageNet normalisation. The image
            is analysed automatically when you choose it or change the model.
          </p>
        </section>

        {/* ------------------------------------------------ right: results */}
        <section className="panel" aria-live="polite">
          <h2>3. Result</h2>

          {error && (
            <div className="error" role="alert">
              {error}
            </div>
          )}

          {!file && !error && <p className="empty">Choose a model and upload an image to see the prediction.</p>}
          {file && loading && (
            <div className="loading">
              <span className="spinner" /> Analysing with {MODEL_INFO[modelId].name}…
            </div>
          )}

          {result && !loading && (
            <>
              <div className="top">
                <div>
                  <span className="label">Predicted class</span>
                  <div className="top-name">{result.predicted_name}</div>
                  <div className="top-code">{result.predicted}</div>
                </div>
                <div className="conf">
                  <span className="label">Confidence</span>
                  <div className="top-name">{pct(result.confidence)}</div>
                </div>
              </div>

              {lowConfidence && (
                <div className="warn">
                  Low confidence (below 50 %): the model is unsure. Treat this result with extra caution.
                </div>
              )}

              <h3>Class probabilities</h3>
              <ul className="bars">
                {sorted.map((p) => (
                  <li key={p.code}>
                    <button
                      type="button"
                      className={`bar-row ${result.explained_class === p.code ? "active" : ""}`}
                      onClick={() => run(file, modelId, p.code)}
                      title={`Show the Grad-CAM for ${p.name}`}
                    >
                      <span className="bar-label">
                        <strong>{p.code}</strong> {p.name}
                      </span>
                      <span className="bar-track">
                        <span className={`bar-fill ${p.code === result.predicted ? "top" : ""}`} style={{ width: `${p.prob * 100}%` }} />
                      </span>
                      <span className="bar-value">{pct(p.prob)}</span>
                    </button>
                  </li>
                ))}
              </ul>
              <p className="hint">Click a class to see which regions support it.</p>

              <h3>Grad-CAM explanation: {result.explained_name}</h3>
              <div className="images">
                <figure>
                  <img src={result.input_image} alt="Preprocessed input (224×224)" />
                  <figcaption>Preprocessed input (224×224)</figcaption>
                </figure>
                <figure>
                  <img src={result.gradcam_image} alt="Grad-CAM heatmap overlay" />
                  <figcaption>Grad-CAM overlay</figcaption>
                </figure>
              </div>
              <div className="legend">
                <span>low attention</span>
                <span className="gradient" />
                <span>high attention</span>
              </div>
              <p className="hint">
                Warm colours show the image regions that pushed the model towards the selected class. Heatmaps help to
                check what the model looks at; they are not proof that a prediction is correct.
              </p>
              <p className="meta">
                {result.model_name} · {result.inference_ms} ms on {result.device}
              </p>
            </>
          )}
        </section>
      </div>

      <footer>
        Trained on HAM10000 (CC BY-NC 4.0): mostly light skin types, two clinical sites, no patient identifiers.
        Results may not hold for other devices, clinics or darker skin types.
      </footer>
    </div>
  );
}
