# 🧪 Contrastive RAGOps Lab

> **A hands-on notebook series building modern AI retrieval systems from scratch**  
> SimCLR · CLIP · Sentence-BERT · NT-Xent · FAISS · LLM Evaluation

---

## 📌 What This Project Covers

This project walks through the full stack of modern representation learning
and retrieval-augmented generation — from the loss function all the way to
a scored, logged RAG pipeline. Every concept is implemented from scratch
in a Jupyter notebook with full docstrings and explanations.

---

## 📓 Notebooks

| # | Notebook | Key Concepts |
|---|----------|-------------|
| 01 | `01_nt_xent_loss.ipynb` | Contrastive loss, temperature τ, positive/negative pairs, training simulation |
| 02 | `02_simclr.ipynb` | Self-supervised vision, data augmentation, projection head, t-SNE visualization |
| 03 | `03_clip.ipynb` | Cross-modal alignment, image↔text similarity matrix, zero-shot classification |
| 04 | `04_sentence_bert.ipynb` | Mean pooling, siamese encoder, cosine similarity, semantic search |
| 05 | `05_faiss.ipynb` | IndexFlatL2, IndexIVFFlat, IndexHNSW, speed vs accuracy benchmark |
| 06 | `06_ragops_eval.ipynb` | Full RAG pipeline, FAISS retrieval, flan-t5 generation, faithfulness/relevance scoring |

---

## 🧠 Concept Map

```
NT-Xent Loss  ──────────────────────────────┐
    │                                        │
    ├──► SimCLR      (image representations) │
    │                                        ├──► Vectors
    ├──► CLIP        (image + text aligned)  │
    │                                        │
    └──► Sentence-BERT (sentence embeddings)─┘
                          │
                          ▼
                       FAISS Index
                          │
                     similarity_search()
                          │
                          ▼
                   Retrieved Passages
                          │
                    flan-t5-base LLM
                          │
                          ▼
                   Grounded Answer
                          │
                    Evaluation Scores
              (faithfulness · relevance · context_util)
```

---

## 🗂️ Project Structure

```
contrastive-ragops-lab/
├── notebooks/
│   ├── 01_nt_xent_loss.ipynb
│   ├── 02_simclr.ipynb
│   ├── 03_clip.ipynb
│   ├── 04_sentence_bert.ipynb
│   ├── 05_faiss.ipynb
│   └── 06_ragops_eval.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

### Option A — Run locally

```bash
git clone https://github.com/Amdu-B/contrastive-ragops-lab
cd contrastive-ragops-lab
pip install -r requirements.txt
jupyter notebook


## 📦 Dependencies

```txt
torch>=2.0.0
torchvision>=0.15.0
faiss-cpu>=1.7.4
sentence-transformers>=2.2.2
transformers>=4.30.0
accelerate
sentencepiece
numpy>=1.24.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
tqdm>=4.65.0
jupyter>=1.0.0
```

Notebooks 01–05 run fully offline with no API key.  
Notebook 06 uses `flan-t5-base` locally — no OpenAI key needed.

---

## 📐 Key Concepts Explained

### NT-Xent Loss
The shared training objective behind SimCLR, CLIP, and Sentence-BERT.
Pulls positive pairs together and pushes all other pairs apart on a unit hypersphere.

### SimCLR
Self-supervised visual representation learning. Two augmented crops of the same
image form a positive pair. No labels needed — the structure of the data provides supervision.

### CLIP
Trains an image encoder and text encoder jointly on 400M (image, caption) pairs.
Enables zero-shot classification: describe a class in plain English, no labeled images required.

### Sentence-BERT
Fine-tunes BERT with a siamese network so sentences get independent embeddings.
Mean pooling over token embeddings produces one vector per sentence — directly usable with FAISS.

### FAISS
Facebook AI Similarity Search. Stores embedding vectors and finds the nearest neighbors
to a query at scale. The retrieval backbone of every RAG system.

### RAGOps Evaluation
Measures three things: faithfulness (is the answer grounded in context?),
relevance (does it answer the question?), and context utilization (were retrieved passages useful?).

---

## 🔗 References

- [SimCLR — Chen et al., 2020](https://arxiv.org/abs/2002.05709)
- [CLIP — Radford et al., 2021](https://arxiv.org/abs/2103.00020)
- [Sentence-BERT — Reimers & Gurevych, 2019](https://arxiv.org/abs/1908.10084)
- [FAISS — Johnson et al., 2017](https://arxiv.org/abs/1702.08734)
- [RAG — Lewis et al., 2020](https://arxiv.org/abs/2005.11401)

---

## 👤 Author

**Amdu-B** — [github.com/Amdu-B](https://github.com/Amdu-B)

---

## 📄 License

MIT — free to use, modify, and share.
