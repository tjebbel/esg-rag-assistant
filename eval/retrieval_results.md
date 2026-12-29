# Retrieval evaluation

| Index text | Questions | Mode | hit@5 | MRR |
|---|---|---|---|---|
| chunk text only | 30 English | keyword | 0.87 | 0.66 |
| chunk text only | 31 Dutch | keyword | 0.32 | 0.27 |
| + Title > Section headers | 30 English | keyword | 0.97 | 0.84 |
| + Title > Section headers | 31 Dutch | keyword | 0.45 | 0.39 |

Embedder: `hashing:1024`. Dense and hybrid rows appear only with a semantic embedding model.
