<<<<<<< HEAD
## \# Narrative Coherence Scorer

## 

## A fine-tuned DistilBERT model that scores the logical coherence of short stories — checking causal flow, character consistency, and narrative order.

## 

## \## Live Demo

## \- \*\*Frontend:\*\* https://huggingface.co/spaces/sk8069/ncs-app

## \- \*\*API:\*\* https://sk8069-ncs-api.hf.space/docs

## \- \*\*Model:\*\* https://huggingface.co/sk8069/ncs-distilbert

## 

## Results

|Metric|Score|
|-|-|
|Val Accuracy|81.5%|
|Test Accuracy|83.5%|
|Test F1|0.835|
|Shuffle detection|82.2%|
|Entity swap detection|82.2%|
|Random insert detection|69.8%|




## Stack

\- \*\*Model:\*\* DistilBERT-base-uncased fine-tuned on ROCStories

\- \*\*Backend:\*\* FastAPI + Uvicorn

\- \*\*Frontend:\*\* Vanilla HTML/CSS/JS with dark glassmorphism UI

\- \*\*Container:\*\* Docker + docker-compose

\- \*\*Deployment:\*\* HuggingFace Spaces



\## Project Structure

narrative-coherence-scorer/

├── backend/

│   ├── app.py               # FastAPI server

│   ├── requirements.txt

│   └── Dockerfile

├── frontend/

│   └── index.html           # Complete UI

├── checkpoints/             # Model weights (not in git)

├── docker-compose.yml

├── README.md

└── BLUEPRINT.md



\## Quick Start (local)

```bash

\# 1. Download best\_model.pt from HF Hub

\#    https://huggingface.co/sk8069/ncs-distilbert



\# 2. Place in checkpoints/best\_model.pt



\# 3. Run backend

cd backend

pip install -r requirements.txt

MODEL\_PATH=../checkpoints/best\_model.pt uvicorn app:app --port 8000



\# 4. Open frontend/index.html in browser

```



\## Docker

```bash

docker-compose up

\# Backend:  http://localhost:7860

\# Frontend: http://localhost:3000

```



\## Dataset

\- ROCStories Winter 2017 + Spring 2016

\- 98,155 stories combined

\- 3 corruption strategies: shuffle, entity\_swap, random\_insert



\## Model Architecture

\- Base: DistilBERT-base-uncased (66M parameters)

\- Fine-tuned: top 4 of 6 transformer layers

\- Task: Binary classification (Coherent vs Incoherent)

\- Training: 2 epochs, batch size 16, lr 2e-5

=======
# narrative-coherence-scorer
Fine-tuned DistilBERT NLP model that scores logical coherence of short stories
>>>>>>> 9fe9426a306ef71c49d3bb7b713b707b0c67e48a
