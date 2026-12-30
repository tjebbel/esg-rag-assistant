# ESG Knowledge Assistant: agentic RAG with verified citations

**An AI assistant that searches documents on EU sustainability reporting, answers only from what it finds, cites a source after every sentence, and checks those citations before you see the answer.**

![tests](https://github.com/tjebbel/esg-rag-assistant/actions/workflows/ci.yml/badge.svg)

**[See recorded answers to the 14 evaluation questions](https://huggingface.co/spaces/Tjebbe/esg-rag-assistant)** (recordings from the evaluation run of 25 December; the page does not call a model, and marks the four answers that the correction below makes outdated).

The knowledge base covers the EU **Voluntary Standard** for sustainability reporting (VS, formerly VSME, adopted as Delegated Regulation (EU) 2026/1560), **CSRD after the Omnibus I Directive**, and **greenhouse gas accounting** for small and medium-sized companies. Add the official texts or your own PDFs and it searches those too.

> *"My company has 40 employees. Do I have to report the gender pay gap?"*
>
> The assistant searches for the B10 disclosure and the size thresholds, looks up B10 in a structured catalog, assembles the passages into numbered sources, answers with a citation after every sentence, and has a second model call check each sentence against its sources. Unsupported sentences are sent back for one revision; anything still unsupported is flagged in the interface.

**In short**

| Question | Answer so far |
|---|---|
| Does it find the right passage? | In the top five for all 33 English questions and 31 of the 34 Dutch ones |
| Are the answers right? | A free 7B model stated all key facts in 32 of 35 answers. A frontier model has not been run on the corrected notes yet |
| Does it say when it does not know? | The 7B model did so for 11 of 18 questions the notes do not cover: [the weak spot](#the-same-questions-with-a-free-local-model) |
| What did the evaluation miss? | Notes that followed the 2025 recommendation instead of the law; [found by reading the source](#measured-answer-quality), not by a score |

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
| Vector search | [`rag/index.py`](rag/index.py), [`rag/embeddings.py`](rag/embeddings.py) | Dense embeddings (multilingual-e5-small via fastembed, runs locally, English and Dutch) and BM25 keyword scoring, fused with reciprocal rank fusion |
| Web search | [`rag/structured.py`](rag/structured.py) | Tavily, switched on when `TAVILY_API_KEY` is set |
| APIs & functions | [`rag/structured.py`](rag/structured.py), [`data/vs_disclosures.json`](data/vs_disclosures.json) | A structured catalog of disclosures B1 to B11 and C1 to C9, and a safe calculator for intensities and unit conversions |
| Context assembly | [`rag/context.py`](rag/context.py) | Pools the hits of every tool call, merges duplicates, ranks them (optionally re-ranked by a cross-encoder) and numbers them S1, S2... within a size budget |
| Grounded answer and check | [`rag/agent.py`](rag/agent.py), [`rag/verify.py`](rag/verify.py) | Answers only from the numbered sources; a judge call checks each sentence against the sources it cites |

### Design choices

* **Hybrid search, because standards are full of codes.** Embeddings understand "nature near my sites"; BM25 nails "B5", "Scope 2" and "NACE". Reciprocal rank fusion combines the two rankings without tuning weights.
* **Research and writing are separate calls.** The research loop only gathers evidence. The answer is written in a fresh call that sees nothing but the question and the numbered sources, which keeps it from drifting into what the model "knows".
* **Every sentence is checked.** Citations to sources that do not exist, factual sentences without a citation, and sentences their sources do not support are caught. Without a judge model a lexical check is used: most words and every number must appear in the cited source.
* **Headings travel with the text.** Chunks keep their heading path ("Basic Module > B10 ..."), which is indexed with the text and shown with every citation. Measured below: it lifts keyword hit@5 from 0.82 to 0.97.
* **Measured, not assumed.** Retrieval and answers are evaluated separately, so a bad answer can be traced to search or to writing. Every design choice in the index has an ablation row.

## Results

Retrieval, measured on 67 questions with the section that should come back (`rag eval --ablation`; full table in [`eval/retrieval_results.md`](eval/retrieval_results.md)). The notes are in English; the 34 Dutch questions ask the same things in Dutch:

| Index text | Mode | 33 English: hit@5 | MRR | 34 Dutch: hit@5 | MRR |
|---|---|---|---|---|---|
| chunk text only | keyword | 0.82 | 0.63 | 0.32 | 0.30 |
| chunk text only | hybrid | 0.91 | 0.67 | 0.88 | 0.68 |
| + Title > Section headers | keyword | 0.97 | 0.80 | 0.44 | 0.36 |
| + Title > Section headers | dense | **1.00** | **0.93** | **0.91** | **0.81** |
| + Title > Section headers | hybrid (default) | **1.00** | 0.87 | **0.91** | 0.80 |

* **Headers are worth keeping.** They raise every row, for example keyword hit@5 from 0.82 to 0.97.
* **Keyword search cannot bridge languages, a multilingual model can.** Dutch questions over English notes share little more than codes such as "B3". With the English embedding model the app started with, 22 of the 34 find their section; with multilingual-e5-small, now the default, 31 do, and English does not suffer. [`eval/embedding_models.md`](eval/embedding_models.md) compares four models.
* **Hybrid search does not beat dense search here.** It finds the passage just as often and ranks it a little lower. It stays the default for exact codes and terms in uploaded documents, which these questions hardly test.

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
* **Four of these answers were right by the notes and wrong by the law.** On 29 December the notes were compared with the text of Regulation (EU) 2026/1560, and some still followed the 2025 recommendation it replaced: GHG intensity in B3, the turnover rate in B8 from 50 employees, training hours by gender. The assistant quoted those notes faithfully, the judge confirmed the citations and the key facts matched, because question, answer and check all came from the same notes. No score in this table can show such a mistake; only a comparison with the primary source can. The notes and questions are corrected, [`vs-changes-since-vsme.md`](data/corpus/vs-changes-since-vsme.md) lists the differences, and a test keeps the old rules out. The answers have not been measured again yet.
* **Fourteen questions is a smoke test**, not a benchmark. The set has since grown to 33 (25 answerable, 8 not), so the next run will not be directly comparable. The whole run cost about $0.51 at $2 and $10 per million tokens.

### The same questions with a free local model

Run on 30 December 2026 with the open model `qwen2.5:7b` through Ollama on a GitHub machine, on the corrected notes ([workflow](.github/workflows/local-model.yml)). The main set has 33 questions; the 20 held-out questions were written before the check in the last two columns was measured:

| Metric | Main (25 + 8) | Held-out (10 + 10) | Main, with coverage check | Held-out, with coverage check |
|---|---|---|---|---|
| Fully correct answers | 22 of 25 | 10 of 10 | 21 of 25 | 10 of 10 |
| Says "not in the sources" when it is not | 5 of 8 | 6 of 10 | 4 of 8 | 6 of 10 |
| Refuses answerable questions | 0 | 0 | 1 | 0 |
| Sentences supported by their citations | 64% | 76% | 65% | 65% |
| Median seconds per question, on a CPU | 97 | 122 | 142 | 157 |

Full tables: [main](eval/answer_results_local.md), [held-out](eval/answer_results_local_held_out.md), [main with check](eval/answer_results_local_coverage.md), [held-out with check](eval/answer_results_local_coverage_held_out.md).

* **It finds the facts and does not always know when to stop.** With the right passages in front of it, a 7B model states the key facts in 32 of 35 answers. But in 7 of the 18 questions the notes do not cover, such as Heineken's emissions, it answered anyway.
* **An extra check did not help, so it is off.** [`rag/coverage.py`](rag/coverage.py) first asks the model to copy the sentence that states the answer, and code checks that the sentence exists. That was meant to stop answers without a source. It refused 10 of the 18 instead of 11, wrongly refused one good question, and took a third longer or more. A model that cannot tell that a passage misses the point cannot pick the right quote either. `CHECK_COVERAGE=true` switches it on for a stronger model, where it has not been measured.
* **An earlier version of this table said 2 of 8.** That was the detector's mistake: it did not know phrasings such as "the sources provided do not state". Main was run again on 30 December with the same scores on every other row and the same number of tokens, and the wider detector finds 5 of 8.
* **The support score is the small model judging itself.** The same model wrote the answers and checked the citations, so that row says less than the others; the key-fact and refusal rows are plain text matches and do not depend on a judge.
* These are different questions and notes than the table above, so the runs cannot be compared row by row. The frontier model has not been run on the corrected set yet.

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
rag index                   # builds the search index (downloads the embedding model once, about 240 MB)
streamlit run app.py
```

From the terminal:

```bash
rag ask "What does disclosure B3 ask for?"
rag eval                   # retrieval per search mode (no LLM)
rag eval --ablation        # index variants and languages (no LLM); --write saves eval/retrieval_results.md
rag eval --models BAAI/bge-small-en-v1.5,intfloat/multilingual-e5-small   # compare embedding models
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

Ollama reads only 4,096 tokens of a prompt by default and drops the rest without saying so; this app sends more. Start it with a larger window: `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`. The app warns when a prompt was probably cut.

Optional: `TAVILY_API_KEY` adds live web search, `RERANK=true` adds a cross-encoder re-ranker, `CHECK_COVERAGE=true` first asks whether the sources state the answer ([`rag/coverage.py`](rag/coverage.py); off by default: it did not help a small model).

## The knowledge base

| Document | What it covers |
|---|---|
| [`vs-overview.md`](data/corpus/vs-overview.md) | What the Voluntary Standard is, how it went from EFRAG's VSME (2024) to a delegated regulation (2026), who it is for |
| [`vs-basic-module.md`](data/corpus/vs-basic-module.md) | Disclosures B1 to B11 and when each applies |
| [`vs-comprehensive-module.md`](data/corpus/vs-comprehensive-module.md) | Disclosures C1 to C9 |
| [`vs-changes-since-vsme.md`](data/corpus/vs-changes-since-vsme.md) | What the adopted standard changed compared with the VSME recommendation of 2025 |
| [`csrd-after-omnibus.md`](data/corpus/csrd-after-omnibus.md) | CSRD scope after Directive (EU) 2026/470, the value-chain cap and the datapoints it covers |
| [`ghg-accounting-basics.md`](data/corpus/ghg-accounting-basics.md) | Scopes 1 to 3, location- and market-based Scope 2, GHG intensity |
| [`energy-data-for-sme-reports.md`](data/corpus/energy-data-for-sme-reports.md) | Collecting energy data for B3: sources, conversions, renewable or not |

These are study notes in plain language, checked in December 2026, each listing its primary sources. A check against EFRAG's VS Digital Template 2.0.1 showed that the delegated act changed one B6 datapoint: it asks for the water *consumed* at sites in water-stress areas, where the 2025 recommendation asked for the water *withdrawn* there. The note now says so. They are not the official text: for anything you file, index the official regulation with the download script and check it there.

## Tests

```bash
pytest          # 54 tests, offline, no API key
ruff check .
```

A scripted stand-in for the LLM drives the research loop, the revision round, the chunk contextualizer, the answer evaluation and a chat turn in the Streamlit app, and a hashing embedder replaces the downloaded model. One test guards a design choice: headers must keep beating plain chunk text in keyword search. [`tests/test_documents.py`](tests/test_documents.py) covers what people upload: files with the same name, damaged and scanned PDFs, text without full stops, and page numbers in citations.

## Trade-offs and what to change next

* **Short written notes instead of the raw legal text.** Summaries of the standard make clean chunks and clear citations, but someone has to check them against the source and keep them current; the correction described above shows what happens otherwise. The next step is to add the official documents and let the evaluation show which source answers better.
* **A small BM25 of its own and a NumPy index.** No vector database to run and every ranking step is readable and tested. Past a few hundred thousand passages this needs pgvector or Qdrant.
* **A multilingual embedding model.** It is three times the download of the English one it replaced (240 against 70 MB) and finds the section for 31 instead of 22 of the 34 Dutch questions. A half-size int8 version exists, but its scores changed with the processor, so it is an option and not the default.
* **A second model call to check citations.** It doubles latency and cost per answer and catches unsupported sentences before the reader sees them. For a compliance topic that is the right side of the trade.
* **First in line:** write key facts for the answer questions from the regulation itself instead of from the notes, so that the evaluation can catch a mistake in the notes.

## Limits

* The judge is itself a model and can be wrong; the interface shows its notes so a person can check.
* The notes summarise the standard as of December 2026. The Basic and Comprehensive Module were checked against the regulation on 29 December 2026, by reading summaries of its paragraphs next to EFRAG's Digital Template 2.0.1, not by a lawyer. Rules change: re-run the download script and re-index when the Commission publishes updates.
* 67 retrieval and 33 answer questions are enough to compare variants, not to estimate accuracy to the percent. Most Dutch questions are translations of the English ones.
* The optional re-ranker (`RERANK=true`) only knows English.
* The vector index is a NumPy matrix searched in full. That is instant for thousands of passages; for millions, put pgvector or Qdrant behind the same `search` method.

## Ideas to extend

* Use the Claude API's native citations (search-result content blocks), which return the exact cited text with guaranteed valid pointers, next to the provider-neutral judge.
* Add Dutch documents, and a multilingual re-ranker.
* Cache answers to frequent questions and show which sources changed since.

## Sources

* Citation quality (summaries based on the abstracts): [Enabling Large Language Models to Generate Text with Citations](https://doi.org/10.18653/v1/2023.emnlp-main.398) (EMNLP 2023; on its ELI5 set even the best models lacked complete citation support half the time), [Correctness is not Faithfulness in Retrieval Augmented Generation Attributions](https://doi.org/10.1145/3731120.3744592) (ICTIR 2025), [ARES](https://doi.org/10.18653/v1/2024.naacl-long.20) (NAACL 2024; automated judges calibrated on a few hundred human labels, the next step for the judge here)
* [Anthropic: Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) and an independent ablation, [Does Document Structure Help Dense Retrieval? (2026)](https://arxiv.org/pdf/2610.10170)
* [Is Agentic RAG worth it? An experimental comparison of RAG approaches (2026)](https://arxiv.org/abs/2601.07711v1)
* [MTEB-NL and E5-NL: embedding benchmark and models for Dutch](https://arxiv.org/html/2509.12340v1)
* [EFRAG VS Digital Template and XBRL Taxonomy](https://www.efrag.org/en/vs-digital-template-and-xbrl-taxonomy)

## License

MIT for the code and the study notes. Official EU texts you download remain subject to their own reuse terms.
