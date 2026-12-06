# Skin lesion classifier (HAM10000): React app

One-page web application for following models: ResNet50, EfficientNet-B0, ViT-B/16. The user chooses a model, uploads an image (or picks a sample), and gets the predicted class, the probability of each of the 7 classes, and a Grad-CAM heatmap.

Educational research prototype. **Not a diagnostic tool.**

## Architecture

```
React (Vite)  ──HTTP /api──▶  FastAPI (Python)  ──▶  PyTorch checkpoints (best.pt)
 frontend/                      backend/app.py
```

A browser cannot run the PyTorch checkpoints directly, so the React page talks to a small Python API that loads the models, preprocesses the image, predicts, and computes Grad-CAM. Preprocessing is the same as the validation/test pipeline in the notebooks: resize to 224×224 (bilinear), ImageNet mean/std normalisation.

## Project structure

```
skin-lesion-app/
├── backend/
│   ├── app.py              # API: preprocessing, prediction, Grad-CAM, error handling
│   ├── requirements.txt
│   ├── models/<model>/best.pt
│   └── samples/            # example images
└── frontend/
    ├── src/App.jsx
    ├── src/api.js, constants.js, App.css
    ├── dist/               # pre-built version (served by the backend)
    └── package.json
```

## 1. Run the backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

A GPU is used if available, otherwise the CPU (a few seconds per image for ViT-B/16).

## 2. Run the frontend

**Option A: simplest.** The folder `frontend/dist` is already built, and the backend serves it. Open <http://localhost:8000>.

**Option B: development mode** (needs Node.js 18+):

```bash
cd frontend
npm install
npm run build
npm run dev
```

## How the app handles errors

| Situation | Behaviour |
|---|---|
| Wrong file type (PDF, GIF...) or file larger than 10 MB | Rejected in the browser with a clear message |
| Corrupted or empty image, image smaller than 32×32 | The API returns 400 and the message is displayed |
| Checkpoint missing | 503: the message says where to copy `best.pt`; the model button is disabled |
| Corrupted checkpoint or wrong architecture | 500 with the loading error |
| GPU out of memory or other runtime error | 500 with an explanation |
| Backend not running | "Cannot reach the server" message |
| Several quick clicks | Only the latest request is displayed |

## API

| Route | Description |
|---|---|
| `GET /api/health` | status and device |
| `GET /api/models` | models and whether their checkpoint exists |
| `GET /api/samples`, `GET /api/samples/{name}` | optional sample images |
| `POST /api/predict` | form fields `file`, `model` (`resnet50`, `efficientnet_b0`, `vit_b_16`), optional `target_class` (class to explain) |

Interactive docs: <http://localhost:8000/docs>.

## Grad-CAM details

The heatmap is `ReLU(Σ αₖ Aᵏ)`, where `Aᵏ` are the feature maps of the last convolutional stage and `αₖ` are the spatial means of the gradients of the class score. Layers used: ResNet50 `layer4[-1]`, EfficientNet-B0 `features[-1]`, ViT-B/16 the tokens before the last attention block (`encoder.layers[-1].ln_1`, class token removed, reshaped to 14×14). Click a class in the probability list to explain that class instead of the predicted one.

## Limitations

- Trained on HAM10000: mostly light skin types, two clinical sites, no patient identifiers; results may not transfer to other devices, clinics or skin types.
- Melanoma is the weakest class in test results (recall 0.47 to 0.68 depending on the model), so a "not melanoma" output must never reassure a user.
- Grad-CAM shows where the model looked, not whether the prediction is correct.
