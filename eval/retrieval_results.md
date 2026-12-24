# Retrieval evaluation

Keyword (BM25) rows were measured offline with `EMBEDDER=hashing rag eval --ablation --write`. Run the same command with the default fastembed model to add dense and hybrid rows.

| Index text | Questions | Mode | hit@5 | MRR |
|---|---|---|---|---|
| chunk text only | 30 English | keyword | 0.87 | 0.66 |
| chunk text only | 8 Dutch | keyword | 0.25 | 0.25 |
| + Title > Section headers | 30 English | keyword | 0.97 | 0.84 |
| + Title > Section headers | 8 Dutch | keyword | 0.50 | 0.34 |

Embedder: `hashing:1024`. Dense and hybrid rows appear only with a semantic embedding model.
