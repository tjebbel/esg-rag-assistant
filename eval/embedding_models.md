# Embedding models compared

`rag eval --models ...` on the built-in notes: 30 English questions and 31 Dutch ones over English text. A hit
means that the right section is among the first five passages. Run on GitHub's Linux machines on 29 December 2026;
the `embedding models` workflow repeats it when the notes, the questions or the index code change.

| Embedding model | Download | Questions | Mode | hit@5 | MRR |
|---|---|---|---|---|---|
| none (keyword search) | | 30 English | keyword | 0.97 | 0.84 |
| BAAI/bge-small-en-v1.5 | 0.07 GB | 30 English | dense | 1.00 | 0.89 |
| | | 30 English | hybrid | 1.00 | 0.84 |
| paraphrase-multilingual-MiniLM-L12-v2 | 0.22 GB | 30 English | dense | 0.97 | 0.90 |
| | | 30 English | hybrid | 1.00 | 0.86 |
| **multilingual-e5-small** (default) | 0.24 GB | 30 English | dense | 1.00 | 0.93 |
| | | 30 English | hybrid | 1.00 | 0.87 |
| multilingual-e5-large | 2.24 GB | 30 English | dense | 1.00 | 0.93 |
| | | 30 English | hybrid | 1.00 | 0.92 |
| none (keyword search) | | 31 Dutch | keyword | 0.45 | 0.39 |
| BAAI/bge-small-en-v1.5 | 0.07 GB | 31 Dutch | dense | 0.61 | 0.49 |
| | | 31 Dutch | hybrid | 0.71 | 0.52 |
| paraphrase-multilingual-MiniLM-L12-v2 | 0.22 GB | 31 Dutch | dense | 0.94 | 0.83 |
| | | 31 Dutch | hybrid | 0.94 | 0.81 |
| **multilingual-e5-small** (default) | 0.24 GB | 31 Dutch | dense | 0.94 | 0.84 |
| | | 31 Dutch | hybrid | 0.94 | 0.81 |
| multilingual-e5-large | 2.24 GB | 31 Dutch | dense | 0.94 | 0.87 |
| | | 31 Dutch | hybrid | 0.94 | 0.86 |

What this decides, and what it does not:

* **A multilingual model is worth it.** With the English model, 22 of 31 Dutch questions find their section in hybrid
  mode; with any of the multilingual ones, 29. English does not suffer.
* **The three multilingual models are equally good here.** They differ by a question at most, which is noise. The
  default is multilingual-e5-small because it reads passages of up to 512 tokens, where MiniLM cuts off at 128, and
  because it is a tenth of the size of e5-large.
* **Precision matters less than reproducibility.** The int8 file of the same model (0.12 GB) scored 0.97 on Dutch in five
  runs and 0.90 in a sixth, on another machine with the same code and data. The half-precision file gave the same
  scores as the full-precision one in every run, so that is the default.
* **Hybrid search does not raise the scores with a good embedding model.** It puts the right passage among the first five just
  as often, and a little lower on average. It stays the default for exact codes and terms in uploaded documents,
  which these questions hardly test.
* **The questions are not independent.** 23 of the 31 Dutch questions are translations of English ones, made to compare
  the languages on equal terms, and the notes are short and clean.
