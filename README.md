# ESG Knowledge Assistant: agentic RAG with verified citations

**An AI assistant that searches documents on EU sustainability reporting, answers only from what it finds, cites a source after every sentence, and checks those citations before you see the answer.**

![tests](https://github.com/tjebbel/esg-rag-assistant/actions/workflows/ci.yml/badge.svg)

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
* **Headings travel with the text.** Chunks keep their heading path ("Basic Module > B10 ..."), which is embedded with the text and shown with every citation.
* **Measured, not assumed.** [`eval/questions.jsonl`](eval/questions.jsonl) holds 18 questions with the section that should come back; `rag eval` reports hit rate and mean reciprocal rank per search mode.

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
rag eval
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

These are study notes I wrote in plain language, reviewed on 19 December 2026, each listing its primary sources. They are not the official text: for anything you file, index the official regulation with the download script and check it there.

## Tests

```bash
pytest
```

The tests run offline and without an API key: a scripted stand-in for the LLM drives the research loop, the revision round and a chat turn in the Streamlit app, and a hashing embedder replaces the downloaded model.

## Limits

* The judge is itself a model and can be wrong; the interface shows its notes so a person can check.
* The notes summarise the standard as of December 2026. Rules change: re-run the download script and re-index when the Commission publishes updates.
* The vector index is a NumPy matrix searched in full. That is instant for thousands of passages; for millions, put pgvector or Qdrant behind the same `search` method.

## Ideas to extend

* Add Dutch-language documents and questions (the embedding model has multilingual variants).
* Answer-quality evaluation: faithfulness and completeness scored per question with an LLM judge.
* Cache answers to frequent questions and show which sources changed since.

## License

MIT for the code and the study notes. Official EU texts you download remain subject to their own reuse terms.
