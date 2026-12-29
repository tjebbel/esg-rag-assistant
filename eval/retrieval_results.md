# Retrieval evaluation

`rag eval --ablation --write` with the default embedding model, run in CI on 29 December 2026 (the `retrieval` job repeats it on every push).

| Index text | Questions | Mode | hit@5 | MRR |
|---|---|---|---|---|
| chunk text only | 30 English | keyword | 0.87 | 0.66 |
| chunk text only | 30 English | dense | 0.90 | 0.80 |
| chunk text only | 30 English | hybrid | 0.93 | 0.71 |
| chunk text only | 31 Dutch | keyword | 0.32 | 0.27 |
| chunk text only | 31 Dutch | dense | 0.87 | 0.75 |
| chunk text only | 31 Dutch | hybrid | 0.87 | 0.71 |
| + Title > Section headers | 30 English | keyword | 0.97 | 0.84 |
| + Title > Section headers | 30 English | dense | 1.00 | 0.93 |
| + Title > Section headers | 30 English | hybrid | 1.00 | 0.87 |
| + Title > Section headers | 31 Dutch | keyword | 0.45 | 0.39 |
| + Title > Section headers | 31 Dutch | dense | 0.94 | 0.84 |
| + Title > Section headers | 31 Dutch | hybrid | 0.94 | 0.81 |

Embedder: `fastembed:intfloat/multilingual-e5-small`. [`embedding_models.md`](embedding_models.md) compares it with three others.
