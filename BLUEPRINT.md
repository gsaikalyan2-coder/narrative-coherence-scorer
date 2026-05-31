# NCS Project Blueprint

## What you need to do after downloading this zip

### Step 1 — Get the model weights
Train on Kaggle (free GPU) using notebooks/train.py
OR retrain locally:
```bash
pip install transformers torch scikit-learn pandas
python notebooks/train.py \
  --train_file data/processed/train.csv \
  --val_file   data/processed/val.csv   \
  --output_dir checkpoints/
```
Place best_model.pt in checkpoints/

### Step 2 — Run locally
```bash
cd backend
pip install -r requirements.txt
MODEL_PATH=../checkpoints/best_model.pt uvicorn app:app --port 8000
# Open frontend/index.html in browser
# Change const API = "http://localhost:8000"
```

### Step 3 — Run with Docker
```bash
docker-compose up
# Backend:  http://localhost:7860
# Frontend: http://localhost:3000
```

### Step 4 — Deploy to HuggingFace
1. Upload best_model.pt to HF Hub:
   huggingface.co/new → Model → upload best_model.pt

2. Create Backend Space (Docker SDK):
   huggingface.co/new-space → name: ncs-api → Docker
   Push backend/ folder to Space repo
   Add HF Secret: MODEL_PATH = /app/checkpoints/best_model.pt

3. Create Frontend Space (Static SDK):
   huggingface.co/new-space → name: ncs-app → Static
   Edit index.html: change API constant to your backend Space URL
   Push frontend/ folder to Space repo

### Step 5 — Push to GitHub
```bash
git init
git add .
git commit -m "feat: narrative coherence scorer — DistilBERT NLP project"
git remote add origin https://github.com/YOUR_USERNAME/narrative-coherence-scorer
git push -u origin main
```

## Key numbers to know
- Val accuracy:  81.5%
- Test accuracy: 83.5%
- Test F1:       0.835
- Model size:    ~255 MB
- Inference:     ~200-400ms on CPU

## Files that need YOUR username
- README.md        → replace YOUR_USERNAME
- BLUEPRINT.md     → replace YOUR_USERNAME
- pipeline_config.json → replace YOUR_USERNAME

## The one file NOT included
- checkpoints/best_model.pt  (255 MB — too large for zip)
  → Train using notebooks/train.py
  → Or download from HF Hub after you upload it
