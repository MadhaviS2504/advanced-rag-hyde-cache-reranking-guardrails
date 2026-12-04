# RAG evaluation guide

## What the evaluation measures

The evaluation harness runs the application's RAG service against the hand-written cases in `seed_questions.yaml`. Each case supplies a question, expected source files, answer keywords, and the feature/profile it is intended to exercise.

The runner reports four Ragas metrics:

- **Faithfulness** — whether the response is supported by its retrieved context.
- **Context precision** — whether retrieved context is relevant to the question.
- **Context recall** — whether the retrieved context covers the reference information.
- **Answer relevancy** — whether the response addresses the question.

It also runs two deterministic checks: a forbidden-keyword check on the answer and a source-overlap check against the golden source list. These complement Ragas; they are not Ragas metrics.

The current YAML file contains 40 cases. `expected_baseline` and `expected_with_feature` are validated as case metadata, but `run_ragas.py` does not compare the measured results to those values or produce a pass/fail decision from them. Review the saved per-question metrics and the `skipped` list when interpreting a run.

## How one run works

1. `run_ragas.py` parses the selected profile and options, then `schema.py` loads and validates the YAML cases.
2. The selected profile supplies the retrieval flags. An optional `--filter` keeps cases for that feature and the `baseline` cases.
3. In the default `service` mode, `ServiceInvoker` calls `run_rag_with_trace_no_cache` directly in the Python process. It does not send an HTTP request to the API. Only `rag` and `web_fallback` intents are supported; unsupported intents and invocation errors are recorded in `skipped`.
4. For each completed case, the runner collects the answer, retrieved contexts, actual sources, and golden reference data.
5. `ragas_adapter.py` builds a Ragas dataset and evaluates it. The reference text is the case's `golden_answer_keywords` joined with commas. The grader uses the configured Groq model; embeddings use the same local Sentence Transformers model as the application.
6. `post_checks.py` adds the forbidden-keyword and source-overlap results. `reporting.py` computes mean Ragas metrics and the count of forbidden-keyword violations, then prints a table.
7. The runner writes the full run—including flags, per-case results, skipped cases, and aggregates—to `eval/results/<UTC timestamp>_<profile>.json`. Use `--output` to choose another path.

The source-overlap result is saved per case, but it is not included in the aggregate or printed table.

## Profile presets

Every profile uses `top_k: 5`.

| Profile | Search mode | Enabled features |
| --- | --- | --- |
| `naive` | dense | None |
| `sparse_only` | sparse | None |
| `hybrid` | hybrid | None |
| `hybrid+rerank` | hybrid | Reranking |
| `hybrid+rerank+hyde` | hybrid | Reranking, HyDE |
| `hybrid+rerank+crag` | hybrid | Reranking, CRAG |
| `all` | hybrid | Reranking, HyDE, CRAG, self-reflection |

These are flag presets, not separate implementations. They are defined in `profiles.py` and passed to the application service for each question.

## File-by-file guide

| File | Responsibility | Where it is called |
| --- | --- | --- |
| `run_ragas.py` | Command-line entry point and run orchestration: loads cases, selects flags, invokes the app, scores results, and writes JSON. | `python -m eval.run_ragas`; invoked by the evaluation targets in the root `Makefile`. |
| `profiles.py` | Defines the retrieval/agent flag combinations listed above. | Imported by `run_ragas.py` when it validates `--profile` and selects flags. |
| `seed_questions.yaml` | Golden evaluation cases and expected metadata. | Loaded by `schema.py` through `run_ragas.py`; can be replaced with `--questions`. |
| `schema.py` | Defines the `Golden` data model and validates the YAML root, fields, IDs, and feature categories. | `run_ragas.py` calls `load_goldens()`. |
| `invokers.py` | Adapts a golden question to the application service and marks unsupported intents as skipped. | `run_ragas.py` creates `ServiceInvoker` in `service` mode. |
| `ragas_adapter.py` | Converts completed rows into a Ragas dataset and runs the four LLM-based metrics. | `run_ragas.py` calls `run()` after collecting responses. |
| `post_checks.py` | Implements the forbidden-keyword and normalized source-overlap checks. | `run_ragas.py` calls both checks for each scored answer. |
| `reporting.py` | Computes aggregate means/violation counts and prints the Markdown-style results table. | `run_ragas.py` calls `aggregate()` and `print_table()`. |
| `results/` | Stores generated, timestamped JSON run reports. | Created by `run_ragas.py` when a run completes. |
| `README.md` | This guide: describes the evaluation flow, functions, data fields, profiles, and current limitations. | Documentation only; not imported at runtime. |

## Method-by-method reference

### `run_ragas.py`

- **`main()`** is the command-line orchestration method. It parses arguments, selects a preset from `PROFILES`, loads cases with `load_goldens()`, and optionally filters them to the selected feature plus `baseline`.
- It creates `ServiceInvoker` for the supported `service` mode. If `api` mode is selected, it exits with a not-implemented message.
- It calls `invoker.invoke()` for each case. `SkippedIntent` and other per-case exceptions are added to `skipped`, allowing later cases to continue.
- For successful calls it builds a row containing the question, answer, retrieved context text, comma-joined answer keywords as `ground_truth`, and actual/golden sources.
- It calls the Ragas adapter once for all successful rows, attaches the returned metrics, and runs both deterministic checks on each row.
- Finally, it creates the output directory, builds the run payload (including `aggregate()`), writes formatted JSON, prints the table with `print_table()`, and prints the output path.
- The `if __name__ == "__main__"` block calls `main()` when launched with `python -m eval.run_ragas`.

### `profiles.py`

This file defines data rather than methods. **`PROFILES`** maps each CLI profile name to `search_mode`, feature-enable flags, and `top_k`. `run_ragas.py` looks up the selected mapping and passes it through the invoker to the RAG service.

### `invokers.py`

- **`SkippedIntent`** is a purpose-specific exception. `ServiceInvoker.invoke()` raises it when an intent cannot be evaluated; `main()` catches it and records a skip rather than treating that case as a successful evaluation.
- **`Invoker.invoke()`** is an abstract interface: implementations must accept a question, flags, and intent, and return a `ChatResponse` plus retrieved chunks. The runner uses the concrete `ServiceInvoker`, not this abstract method directly.
- **`ServiceInvoker.invoke()`** checks that the intent is `rag` or `web_fallback`. A web-fallback case is skipped if `TAVILY_API_KEY` is not configured. Otherwise, it calls the application's `run_rag_with_trace_no_cache(question, flags)` and returns its response and chunks.

### `ragas_adapter.py`

- **`METRICS`** lists the four Ragas metric objects used by every scored run.
- **`_get_ragas_llm()`** configures the OpenAI-compatible client to use Groq's API endpoint and creates the grader using `settings.llm_model_grader`.
- **`_get_ragas_embeddings()`** adapts the application's local Sentence Transformers embeddings for Ragas.
- **`build_dataset(rows)`** maps the runner's row dictionaries to Ragas dataset columns: `user_input`, `response`, `retrieved_contexts`, and `reference`.
- **`run(rows)`** returns an empty list for no rows. Otherwise it builds the dataset, calls `ragas.evaluate()` with the metrics, LLM, and embeddings, and converts the results to a list of dictionaries. `main()` attaches those dictionaries to the original rows in order.

### `post_checks.py`

- **`forbidden_keywords_check(answer, forbidden)`** searches the answer case-insensitively for each forbidden string. It returns `passed` and the list of matching strings; matches are substring-based, not whole-word-based.
- **`source_overlap(actual, golden)`** compares actual and expected source names after normalization. Its inner **`_norm()`** trims whitespace, lowercases, removes directory components, and drops the file extension. The result includes the fraction of unique golden sources matched, the matched names, and the missed names. An empty golden-source set produces an overlap percentage of zero.

### `reporting.py`

- **`METRIC_KEYS`** identifies the Ragas scores included in aggregate means.
- **`aggregate(rows)`** averages each available, non-null metric and rounds it to three decimal places; if no values exist for a metric, it returns `None`. It also counts rows whose forbidden-keyword check failed. It does not aggregate source overlap.
- **`print_table(payload)`** prints the profile, mode, skipped count, a per-question table, and an aggregate row. If there are no scored rows, it prints a no-rows message and returns without printing the aggregate.

### `schema.py`

- **`INTENT`** and **`FEATURE`** are the allowed literal values for case intents and feature categories.
- **`Golden`** is the Pydantic model for one YAML case. It validates the ID format (`q-` plus three digits), nonempty question/source/keyword fields, allowed intent and feature values, expected outcomes, notes, and optional forbidden keywords.
- **`Golden.check_expected_with_feature()`** is a Pydantic after-validator that rejects a case unless `expected_with_feature` is `pass`.
- **`load_goldens(path)`** reads YAML, requires a list at the root, validates every entry as a `Golden`, and rejects duplicate IDs. It warns—but does not fail—if any declared feature category has no cases, then returns the validated list.

### `seed_questions.yaml`

This file contains cases, not executable methods. Each case uses these fields:

| Field | Meaning |
| --- | --- |
| `id` | Stable case identifier, validated as `q-NNN`. |
| `question` | User question sent to the RAG service. |
| `intent` | Selects the kind of operation; the service invoker currently supports `rag` and `web_fallback`. |
| `golden_sources` | Expected source filenames used by the source-overlap check. |
| `golden_answer_keywords` | Reference keywords joined into the reference text for Ragas. |
| `demonstrates_feature` | Feature category used by `--filter` and shown in reports. |
| `expected_baseline` | Pass/fail annotation for the baseline; retained as metadata, not compared to measured scores by the runner. |
| `expected_with_feature` | Must be `pass`; validated by the schema but not compared to measured scores by the runner. |
| `notes` | Human explanation of the case's purpose. |
| `forbidden_keywords` | Optional strings that must not appear in the generated answer. |

## Running evaluations

Run commands from the `EnterpriseRAG_live-main` project root. Install the development and `local-embeddings` extras, plus `local-rerank` for profiles that use reranking. Configure a valid `GROQ_API_KEY`; Ragas uses Groq for grading and the local Hugging Face Sentence Transformers model for embeddings. Groq inference is hosted and may be rate-limited or billed according to the account/model plan. The application service also needs the backing services required by the selected cases.

```powershell
uv sync --extra dev --extra local-embeddings
uv run --extra dev --extra local-embeddings python -m eval.run_ragas --profile naive
uv run --extra dev --extra local-embeddings --extra local-rerank python -m eval.run_ragas --profile hybrid+rerank+hyde --filter hyde
uv run --extra dev --extra local-embeddings --extra local-rerank python -m eval.run_ragas --profile all --output eval/results/manual-run.json
```

The `--mode` default is `service`. `--mode api` currently exits with a “not yet implemented” message.

The root `Makefile` provides `eval-baseline`, `eval-hybrid`, `eval-rerank`, `eval-hyde`, `eval-crag`, and `eval-all` targets. `make eval` runs the baseline and `all` profiles, then invokes `make eval-diff`.

**Known limitation:** the Makefile's `eval-diff` target runs `python -m eval.diff`, but there is currently no `eval/diff.py` module. The baseline and `all` runs can still produce JSON reports, but no comparison is generated. The Makefile's fallback message may mask the missing-module error and misleadingly say that result files are missing.
