# ESG Knowledge Assistant: agentic RAG with verified citations

**An AI assistant that searches documents on EU sustainability reporting, answers only from what it finds, cites a source after every sentence, and checks those citations before you see the answer.**

![tests](https://github.com/tjebbel/esg-rag-assistant/actions/workflows/ci.yml/badge.svg)

**[See recorded answers to the 14 evaluation questions](https://huggingface.co/spaces/Tjebbe/esg-rag-assistant)** (recordings from the evaluation run; the page does not call a model).

The knowledge base covers the EU **Voluntary Standard** for sustainability reporting (VS, formerly VSME, adopted as Delegated Regulation (EU) 2026/1560), **CSRD after the Omnibus I Directive**, and **greenhouse gas accounting** for small and medium-sized companies. Add the official texts or your own PDFs and it searches those too.

> *"My company has 40 employees. Do I have to report the gender pay gap?"*
>
> The assistant searches for the B10 disclosure and the size thresholds, looks up B10 in a structured catalog, assembles the passages into numbered sources, answers with a citation after every sentence, and has a second model call check each sentence against its sources. Unsupported sentences are sent back for one revision; anything still unsupported is flagged in the interface.

## How it works

```mermaid
flowchart TD
    Q["User query<br/>natural-language question"] --> O["Agent orchestrator<br/>plans and selects tools"]
    O --> V["Vector search<br/>hybrid: embeddings + BM25"]
    O --> W["Web search<br/>live external info (optional)"]
    O --> F["APIs & functions<br/>disclosure catalog, calculator"]
    V --> C["Context assembly<br/>merges and ranks results"]
    W --> C
    F --> C
    O -. "may re-query" .-> O
    C --> A["Grounded answer<br/>a citation after every sentence"]
    A --> K["Citation check<br/>LLM judge, one revision"]
```

| Box in the diagram | Where it lives | What it does |
|---|---|---|
| Agent orchestrator | [`rag/agent.py`](rag/agent.py) | Tool-calling research loop: searches each part of the question, re-queries with other words when evidence is thin, stops when the evidence covers the question |
| Vector search | [`rag/index.py`](rag/index.py), [`rag/embeddings.py`](rag/embeddings.py) | Dense embeddings (bge-small via fastembed, runs locally) and BM25 keyword scoring, fused with reciprocal rank fusion |
| Web search | [`rag/structured.py`](rag/structured.py) | Tavily, switched on when `TAVILY_API_KEY` is set |
| APIs & functions | [`rag/structured.py`](rag/structured.py), [`data/vs_disclosures.json`](data/vs_disclosures.json) | A structured catalog of disclosures B1 to B11 and C1 to C9, and a safe calculator for intensities and unit conversions |
| Context assembly | [`rag/context.py`](rag/context.py) | Pools the hits of every tool call, merges duplicates, ranks them (optionally re-ranked by a cross-encoder) and numbers them S1, S2... within a size budget |
| Grounded answer and check | [`rag/agent.py`](rag/agent.py), [`rag/verify.py`](rag/verify.py) | Answers only from the numbered sources; a judge call checks each sentence against the sources it cites |

### Design choices

* **Hybrid search, because standards are full of codes.** Embeddings understand "nature near my sites"; BM25 nails "B5", "Scope 2" and "NACE". Reciprocal rank fusion combines the two rankings without tuning weights.
* **Research and writing are separate calls.** The research loop only gathers evidence. The answer is written in a fresh call that sees nothing but the question and the numbered sources, which keeps it from drifting into what the model "knows".
* **Every sentence is checked.** Citations to sources that do not exist, factual sentences without a citation, and sentences their sources do not support are caught. Without a judge model a lexical check is used: most words and every number must appear in the cited source.
* **Headings travel with the text.** Chunks keep their heading path ("Basic Module > B10 ..."), which is indexed with the text and shown with every citation. Measured below: it lifts keyword hit@5 from 0.87 to 0.97.
* **Measured, not assumed.** Retrieval and answers are evaluated separately, so a bad answer can be traced to search or to writing. Every design choice in the index has an ablation row.

## Results

Retrieval, measured offline on 38 questions with the section that should come back (`rag eval --ablation`):

| Index text | Questions | Mode | hit@5 | MRR |
|---|---|---|---|---|
| chunk text only | 30 English | keyword | 0.87 | 0.66 |
| + Title > Section headers | 30 English | keyword | **0.97** | **0.84** |
| chunk text only | 8 Dutch | keyword | 0.25 | 0.25 |
| + Title > Section headers | 8 Dutch | keyword | 0.50 | 0.34 |

Two findings. Headers are worth keeping: the right passage comes first for 73% of the English questions instead of 57%. And keyword search cannot bridge languages: Dutch questions over English notes only find passages that share codes such as "B3" or "CSRD". That gap is what a multilingual embedding model is for (set `EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`). Dense and hybrid rows need the embedding model download, so they are computed in CI (see the `retrieval` job's summary) or on your machine with the same command; the table in [`eval/retrieval_results.md`](eval/retrieval_results.md) grows with them.

Answers (`rag eval --answers`, needs an LLM) are scored on 10 answerable questions with key facts that must appear and 4 questions the knowledge base cannot answer, such as the Dutch corporate tax rate, where the right answer is "the sources do not cover this". The report lists fully correct answers, key-fact recall, the share of sentences their citations support, refusals on unanswerable questions, false refusals, latency, tokens and cost.

### Measured answer quality

Run on 25 December 2026 with `claude-sonnet-5-5` ([`eval/answer_results.md`](eval/answer_results.md), every answer in [`eval/answer_results.json`](eval/answer_results.json)):

| Metric | Value |
|---|---|
| Fully correct answers (all key facts, no refusal) | 80% (8 of 10) |
| Key-fact recall | 100% |
| Sentences supported by their citations | 90% |
| Says "not in the sources" when it is not | 75% (3 of 4) |
| Answers revised after the citation check | 86% |
| Median seconds per question | 16.1 |
| Tokens per question | 13,006 |

How to read this:

* **All three misses come from how refusals are detected.** The two "refused" answers are complete and contain every key fact; each ends by naming one detail the sources do not cover, and the detector reads that sentence as a refusal. The third said the sources name no bank and no interest rates, then added what the sources do say about bank data requests, which the detector counts as answering. On a closer read, none of the three is a wrong answer. The detector now looks only at the opening paragraph; re-scoring the same stored answers with it gives 10 of 10 and 4 of 4. The table shows the run as it was first scored.
* **Part of the unsupported 10% was the checker's fault.** Of the ten rejected sentences in the answerable questions, four only announced a list ("The datapoints are:"), which states nothing to back up. The checker now skips such lead-ins and honest "the sources do not give ..." sentences, and the result of a calculation counts as a source that can be cited. Re-scoring the same stored answers without the four lead-ins gives 94% (90 of 96). Six sentences remain without support.
* **The 90% measures correctness, not faithfulness.** It says the cited passage supports the sentence. It does not say the model used that passage: research separates the two and finds that up to 57% of citations can be attached after the fact to something the model already "knew" ([Wallat et al. 2025](https://doi.org/10.1145/3731120.3744592)). `rag eval --answers --grounding` now tests this: it takes away the sources that hold the key facts, asks again, and counts how often the facts come back anyway. It has not been run yet.
* **The revision round fires on most answers (86%)**, which roughly doubles latency and tokens. Whether it earns that has not been measured yet; `--no-revision` runs the same questions without it.
* **Fourteen questions is a smoke test**, not a benchmark. The set has since grown to 30 (22 answerable, 8 not), so the next run will not be directly comparable. The whole run cost about $0.51 at $2 and $10 per million tokens.

### Contextual retrieval, opt-in and measured

Anthropic's contextual retrieval prepends an LLM-written sentence that situates each chunk in its document before indexing; in Anthropic's tests it cut failed retrievals by 35%, by 49% together with contextual BM25, and by 67% with a re-ranker. Independent evaluations report smaller gains, so here it is a switch, not a default:

```bash
rag contextualize          # one LLM call per chunk, cached in data/contexts.json
rag eval --ablation        # adds the "+ headers + LLM chunk context" rows
```

## Run it

You need Python 3.11 or newer.

```bash
git clone https://github.com/tjebbel/esg-rag-assistant.git
cd esg-rag-assistant
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # then add your API key
rag index                   # builds the search index (downloads the embedding model once, about 70 MB)
streamlit run app.py
```

From the terminal:

```bash
rag ask "What does disclosure B3 ask for?"
rag eval                   # retrieval per search mode (no LLM)
rag eval --ablation        # index variants and languages (no LLM); --write saves eval/retrieval_results.md
rag eval --answers --write # answer-level evaluation (LLM); saves eval/answer_results.md
rag eval --answers --grounding --write      # also: do the facts disappear without their source?
rag eval --answers --no-revision --write    # the same questions without the revision round
```

Index the official texts as well:

```bash
python scripts/download_official.py   # Delegated Regulation (EU) 2026/1560 and Recommendation (EU) 2025/1710 from EUR-Lex
rag index
```

### Choose a model

| Provider | Setting | Default model |
|---|---|---|
| Anthropic | `LLM_PROVIDER=anthropic` + `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` |
| OpenAI | `LLM_PROVIDER=openai` + `OPENAI_API_KEY` | `gpt-5-mini` |
| Ollama (free, local) | `LLM_PROVIDER=ollama`, then `ollama pull qwen2.5:7b` | `qwen2.5:7b` |

Optional: `TAVILY_API_KEY` adds live web search, `RERANK=true` adds a cross-encoder re-ranker.

## The knowledge base

| Document | What it covers |
|---|---|
| [`vs-overview.md`](data/corpus/vs-overview.md) | What the Voluntary Standard is, how it went from EFRAG's VSME (2024) to a delegated regulation (2026), who it is for |
| [`vs-basic-module.md`](data/corpus/vs-basic-module.md) | Disclosures B1 to B11 and when each applies |
| [`vs-comprehensive-module.md`](data/corpus/vs-comprehensive-module.md) | Disclosures C1 to C9 |
| [`csrd-after-omnibus.md`](data/corpus/csrd-after-omnibus.md) | CSRD scope after Directive (EU) 2026/470 and the value-chain cap |
| [`ghg-accounting-basics.md`](data/corpus/ghg-accounting-basics.md) | Scopes 1 to 3, location- and market-based Scope 2, GHG intensity |
| [`energy-data-for-sme-reports.md`](data/corpus/energy-data-for-sme-reports.md) | Collecting energy data for B3: sources, conversions, renewable or not |

These are study notes in plain language, checked in December 2026, each listing its primary sources. A check against EFRAG's VS Digital Template 2.0.1 showed that the delegated act changed one B6 datapoint: it asks for the water *consumed* at sites in water-stress areas, where the 2025 recommendation asked for the water *withdrawn* there. The note now says so. They are not the official text: for anything you file, index the official regulation with the download script and check it there.

## Tests

```bash
pytest          # 34 tests, offline, no API key
ruff check .
```

A scripted stand-in for the LLM drives the research loop, the revision round, the chunk contextualizer, the answer evaluation and a chat turn in the Streamlit app, and a hashing embedder replaces the downloaded model. One test guards a design choice: headers must keep beating plain chunk text in keyword search.

## Trade-offs and what I would change

* **Short written notes instead of the raw legal text.** Summaries of the standard make clean chunks and clear citations, but someone has to keep them current. I would add the official documents next to them and let the evaluation show which source answers better.
* **My own BM25 and a NumPy index.** No vector database to run and every ranking step is readable and tested. Past a few hundred thousand passages this needs pgvector or Qdrant.
* **An English embedding model.** It is small and fast, and the ablation shows the price: Dutch questions reach 0.62 hit@5 against 1.00 for English. A multilingual model should become the default.
* **A second model call to check citations.** It doubles latency and cost per answer and catches unsupported sentences before the reader sees them. For a compliance topic I think that is the right side of the trade.
* **What I would change first:** grow the answer-level questions beyond 30, because retrieval scores alone hide whether the final answer is right.

## Limits

* The judge is itself a model and can be wrong; the interface shows its notes so a person can check.
* The notes summarise the standard as of December 2026. Rules change: re-run the download script and re-index when the Commission publishes updates.
* 38 retrieval and 30 answer questions are enough to compare variants, not to estimate accuracy to the percent.
* The vector index is a NumPy matrix searched in full. That is instant for thousands of passages; for millions, put pgvector or Qdrant behind the same `search` method.

## Ideas to extend

* Use the Claude API's native citations (search-result content blocks), which return the exact cited text with guaranteed valid pointers, next to the provider-neutral judge.
* Make a multilingual embedding model the default and add Dutch documents.
* Cache answers to frequent questions and show which sources changed since.

## Sources

* Citation quality (summaries based on the abstracts): [Enabling Large Language Models to Generate Text with Citations](https://doi.org/10.18653/v1/2023.emnlp-main.398) (EMNLP 2023; on its ELI5 set even the best models lacked complete citation support half the time), [Correctness is not Faithfulness in Retrieval Augmented Generation Attributions](https://doi.org/10.1145/3731120.3744592) (ICTIR 2025), [ARES](https://doi.org/10.18653/v1/2024.naacl-long.20) (NAACL 2024; automated judges calibrated on a few hundred human labels, the next step for the judge here)
* [Anthropic: Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) and an independent ablation, [Does Document Structure Help Dense Retrieval? (2026)](https://arxiv.org/pdf/2610.10170)
* [Is Agentic RAG worth it? An experimental comparison of RAG approaches (2026)](https://arxiv.org/abs/2601.07711v1)
* [MTEB-NL and E5-NL: embedding benchmark and models for Dutch](https://arxiv.org/html/2509.12340v1)
* [EFRAG VS Digital Template and XBRL Taxonomy](https://www.efrag.org/en/vs-digital-template-and-xbrl-taxonomy)

## License

MIT for the code and the study notes. Official EU texts you download remain subject to their own reuse terms.
