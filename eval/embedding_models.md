# Embedding models compared

`rag eval --models ...` on the built-in notes: 33 English questions and 34 Dutch ones over English text. A hit
means that the right section is among the first five passages. Run on GitHub's Linux machines on 29 December 2026;
the `embedding models` workflow repeats it when the notes, the questions or the index code change.

| Embedding model | Download | Questions | Mode | hit@5 | MRR |
|---|---|---|---|---|---|
| none (keyword search) | | 33 English | keyword | 0.97 | 0.80 |
| BAAI/bge-small-en-v1.5 | 0.07 GB | 33 English | dense | 1.00 | 0.93 |
| | | 33 English | hybrid | 1.00 | 0.88 |
| paraphrase-multilingual-MiniLM-L12-v2 | 0.22 GB | 33 English | dense | 0.97 | 0.84 |
| | | 33 English | hybrid | 1.00 | 0.86 |
| **multilingual-e5-small** (default) | 0.24 GB | 33 English | dense | 1.00 | 0.93 |
| | | 33 English | hybrid | 1.00 | 0.87 |
| multilingual-e5-large | 2.24 GB | 33 English | dense | 1.00 | 0.92 |
| | | 33 English | hybrid | 1.00 | 0.89 |
| none (keyword search) | | 34 Dutch | keyword | 0.44 | 0.36 |
| BAAI/bge-small-en-v1.5 | 0.07 GB | 34 Dutch | dense | 0.59 | 0.44 |
| | | 34 Dutch | hybrid | 0.65 | 0.49 |
| paraphrase-multilingual-MiniLM-L12-v2 | 0.22 GB | 34 Dutch | dense | 0.97 | 0.79 |
| | | 34 Dutch | hybrid | 0.94 | 0.79 |
| **multilingual-e5-small** (default) | 0.24 GB | 34 Dutch | dense | 0.91 | 0.81 |
| | | 34 Dutch | hybrid | 0.91 | 0.80 |
| multilingual-e5-large | 2.24 GB | 34 Dutch | dense | 0.94 | 0.88 |
| | | 34 Dutch | hybrid | 0.94 | 0.87 |

What this decides, and what it does not:

* **A multilingual model is worth it.** With the English model, 22 of 34 Dutch questions find their section in hybrid
  mode; with the multilingual ones, 31 or 32. English does not suffer.
* **The three multilingual models are equally good here.** They differ by one or two questions, which is noise. The
  default is multilingual-e5-small because it reads passages of up to 512 tokens, where MiniLM cuts off at 128, and
  because it is a tenth of the size of e5-large.
* **Precision matters less than reproducibility.** The int8 file of the same model (0.12 GB) scored 0.97 on the 31 Dutch questions of
  an earlier version in five runs and 0.90 in a sixth, on another machine with the same code and data. The half-precision file gave the same
  scores as the full-precision one in every run, so that is the default.
* **Hybrid search does not raise the scores with a good embedding model.** It puts the right passage among the first five just
  as often, and a little lower on average. It stays the default for exact codes and terms in uploaded documents,
  which these questions hardly test.
* **The questions are not independent.** 26 of the 34 Dutch questions are translations of English ones, made to compare
  the languages on equal terms, and the notes are short and clean.
