# Retrieval evaluation

`rag eval --ablation --write` with the default embedding model, run in CI on 29 December 2026 (the `retrieval` job repeats it on every push).

| Index text | Questions | Mode | hit@5 | MRR |
|---|---|---|---|---|
| chunk text only | 33 English | keyword | 0.82 | 0.63 |
| chunk text only | 33 English | dense | 0.94 | 0.72 |
| chunk text only | 33 English | hybrid | 0.91 | 0.67 |
| chunk text only | 34 Dutch | keyword | 0.32 | 0.30 |
| chunk text only | 34 Dutch | dense | 0.88 | 0.71 |
| chunk text only | 34 Dutch | hybrid | 0.88 | 0.68 |
| + Title > Section headers | 33 English | keyword | 0.97 | 0.80 |
| + Title > Section headers | 33 English | dense | 1.00 | 0.93 |
| + Title > Section headers | 33 English | hybrid | 1.00 | 0.87 |
| + Title > Section headers | 34 Dutch | keyword | 0.44 | 0.36 |
| + Title > Section headers | 34 Dutch | dense | 0.91 | 0.81 |
| + Title > Section headers | 34 Dutch | hybrid | 0.91 | 0.80 |

Embedder: `fastembed:intfloat/multilingual-e5-small`. [`embedding_models.md`](embedding_models.md) compares it with three others.
