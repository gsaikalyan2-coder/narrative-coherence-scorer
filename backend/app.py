from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import torch, torch.nn as nn, time, os
from huggingface_hub import hf_hub_download
from transformers.models.distilbert.tokenization_distilbert_fast import DistilBertTokenizerFast
from transformers.models.distilbert.modeling_distilbert import DistilBertModel

app = FastAPI(title="Narrative Coherence Scorer API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

DEVICE     = "cpu"
MAX_LEN    = 96
MODEL_REPO = os.environ.get("MODEL_REPO", "sk8069/ncs-distilbert")

class NCSModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.distilbert     = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.pre_classifier = nn.Linear(768, 768)
        self.classifier     = nn.Linear(768, 2)
        self.dropout        = nn.Dropout(0.3)
    def forward(self, input_ids, attention_mask):
        out    = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = self.pre_classifier(out.last_hidden_state[:, 0])
        hidden = nn.ReLU()(hidden)
        hidden = self.dropout(hidden)
        return self.classifier(hidden)

print("Loading model from HF Hub...")
ckpt_path  = hf_hub_download(repo_id=MODEL_REPO, filename="best_model.pt")
tokenizer  = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
model      = NCSModel()
for i in range(2):
    for p in model.distilbert.transformer.layer[i].parameters():
        p.requires_grad = False
checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
state      = {k:v for k,v in checkpoint["model_state"].items()
              if k.startswith("distilbert.") or k in
              ["pre_classifier.weight","pre_classifier.bias",
               "classifier.weight","classifier.bias"]}
model.load_state_dict(state, strict=False)
model.eval()
print(f"Model loaded — val_acc={checkpoint['val_acc']:.4f}")


class StoryInput(BaseModel):
    text: str

class ScoreOutput(BaseModel):
    score:         float
    score_pct:     int
    label:         str
    verdict:       str
    sentences:     List[str]
    n_sentences:   int
    processing_ms: float

class BatchInput(BaseModel):
    stories: List[str]


def score_one(text):
    t0  = time.time()
    enc = tokenizer(text.strip(), max_length=MAX_LEN,
                    truncation=True, padding="max_length",
                    return_tensors="pt")
    with torch.no_grad():
        score = torch.softmax(
            model(enc["input_ids"], enc["attention_mask"]),
            dim=-1)[0,1].item()
    label = "Coherent" if score >= 0.5 else "Incoherent"
    if score >= 0.8:
        verdict = "This story flows logically with consistent characters and clear causal connections."
    elif score >= 0.6:
        verdict = "This story is mostly coherent with minor inconsistencies."
    elif score >= 0.4:
        verdict = "This story has noticeable coherence issues."
    else:
        verdict = "This story has significant coherence problems."
    sents = [s.strip() for s in text.split(".") if s.strip()]
    return ScoreOutput(
        score=round(score,4),
        score_pct=int(round(score*100)),
        label=label,
        verdict=verdict,
        sentences=sents,
        n_sentences=len(sents),
        processing_ms=round((time.time()-t0)*1000,2)
    )


@app.get("/")
def root():
    return {"name":"Narrative Coherence Scorer API","version":"1.0.0"}

@app.get("/health")
def health():
    return {"status":"ok","model":"distilbert-base-uncased",
            "val_acc":checkpoint["val_acc"],"device":DEVICE}

@app.post("/score", response_model=ScoreOutput)
def score_story(p: StoryInput):
    try: return score_one(p.text)
    except Exception as e: raise HTTPException(500, str(e))

@app.post("/batch")
def score_batch(p: BatchInput):
    try: return {"results":[score_one(t) for t in p.stories[:20]],
                 "count":min(len(p.stories),20)}
    except Exception as e: raise HTTPException(500, str(e))

@app.get("/examples")
def examples():
    return {
        "coherent":{
            "text":"Maria decided to bake a cake for her friend. She gathered all the ingredients. She mixed everything carefully. The cake came out golden. Her friend was delighted.",
            "expected":"Coherent"
        },
        "incoherent":{
            "text":"The cake came out golden. Maria decided to bake. The stock market crashed. She gathered ingredients. Her friend was delighted.",
            "expected":"Incoherent"
        }
    }