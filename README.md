# SIXENSE — AI-Powered Smart Audio Intelligence Suite

Monorepo skeleton for **Team SIXENSE** (Samsung Innovation Campus AI Capstone).

## Repository Structure

```text
sixense-monorepo/
├── backend/
│   ├── main.py                     # FastAPI entrypoint (/api/predict/{tool_name})
│   ├── requirements.txt
│   ├── core/
│   │   ├── interface.py            # BaseAudioTool & PredictionResult contract
│   │   └── preprocessing.py        # Shared audio loading, resampling & Mel/MFCC helpers
│   └── tools/
│       ├── street_sounds/          # Owner: Anthony Tabet
│       ├── deepfake/               # Owner: Anthony Tabet with help of Anthony-Charbel Rouhana Younes
│       ├── baby_audio/             # Owner: Anthony Tabet
│       ├── emotion/                # Owner: Christy Khalifé
│       ├── localization/           # Owner: Anthony-Charbel Rouhana Younes
│       ├── music_transcription/    # Owner: Michael Osta
│       └── pronunciation/          # Owner: Mohammad Assaf
└── frontend/
    ├── package.json
    ├── vite.config.js              # Proxies /api to http://localhost:8000
    └── src/
        ├── App.jsx                 # Main SIXENSE dashboard
        ├── toolsConfig.js          # Metadata for all 7 tools
        └── components/
            ├── AudioInput.jsx      # File upload + browser mic recording
            └── ResultCard.jsx      # Standardized score & metadata renderer
```

## Quick Start

### 1. Run the FastAPI Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 2. Run the React Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

## How Teammates Plug In Their Models

Each member works strictly inside their own `backend/tools/<tool_name>/` folder:
1. Place model weights or training scripts inside `backend/tools/<tool_name>/`.
2. In `predictor.py`, load your model inside `load_model(self)` (runs once when FastAPI starts).
3. Replace the dummy return inside `predict(self, audio, sample_rate, **kwargs)` with your real inference and return a `PredictionResult`.
4. Do not modify `core/interface.py` or `frontend/` unless agreed by the team—every tool automatically works with the UI once `PredictionResult` is returned.
