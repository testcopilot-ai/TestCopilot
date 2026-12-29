# Configuration reference

JSON configuration is copied into each CLI run manifest. Unknown fields are rejected. These defaults support deployment, not historical reconstruction. The user must select exact experimental settings.

| Key | Default / interpretation |
|---|---|
| backend | openai; local for exact DeepSeek-Coder-6.7B-Instruct, api for explicit hosted DeepSeek |
| model | gpt-4-turbo (provider must still make it available) |
| temperature | 0.2 |
| max_tokens | null (provider/model default; specify explicit experimental token budget if known) |
| sleep | 0.2 seconds between requests |
| timeout | 120 seconds per model HTTP request |
| local_port | 8000, loopback only |
| generation, validation, repair | Optional model/temperature/max_tokens/backend/timeout/sleep/local_port overrides |
| initial_count | 3 requested candidate suites |
| scenario_count | 6 requested scenarios |
| context_candidates | 8 requested cues |
| context_top_k | 3 |
| context_iterations | 3 (positive); S-CGF T_max |
| alpha | 0.4 |
| theta_ctx | 0.85; termination strictly greater than the threshold |
| embedding_model | sentence-transformers/all-MiniLM-L6-v2 (configurable local path) |
| nli_model | MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli (configurable checkpoint; named NLI labels required) |
| nli_device | -1 (CPU; GPU ordinal otherwise) |
| context_mode | scgf; pilot uses original supplementary critic-on-cues implementation instead |
| max_retries | 3; integer 0–3, denotes repair calls, not validation invocations |
| generation_call_limit | null, no global limit; positive integer caps requests per CLI invocation |
| refinement_call_limit | null, no global limit; positive integer shared between validation and repair |

The role-specific transport settings allow different generator, validation and repair models; no silent model substitution. Generation and refinement are bounded by the task count, explicit component budgets, configured HTTP timeout and optional total call limits. Model responses can be malformed or truncated; these appear as errors, not PASS. API quotas/authentication failures can stop the command; use new output directories when retrying. Logs retain model identifiers and provider token counts when returned. Hosted model availability, exact model revisions, and token budgets vary; record the actual settings and responses.

S-CGF uses a normalized BM25 score from the supplementary code and cosine similarity from the configured embeddings. BM25/cosine normalization, default candidate counts, checkpoint selection, thresholds and retry limits are specified explicitly; only alpha 0.4, theta 0.85 and max repair attempts 3 are set from the revised description. The default checkpoint identifiers and deployment counts are not certified historical settings.

Evaluation arguments: `--exec-timeout` (seconds), `--jobs` (concurrent mutant workers, default 1), `--coverage`, `--accept-execution-risk`. Generation `--allow-model-calls` is separate from evaluation execution authorization. Use new directories to preserve previous results.
