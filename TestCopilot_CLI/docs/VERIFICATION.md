# Verification record

Checked locally on Python 3.12.16, without calling hosted models or a local inference server.

| Check | Result |
|---|---|
| Build wheel from pyproject.toml and install without network dependencies | Pass |
| Installed console command, help, version, doctor | Pass |
| CLI offline self-test | 9 passed, 1 skipped (actual pytest test; dependency unavailable) |
| Existing GPT validation script --self_test | 12 passed |
| Existing DeepSeek validation script --self_test | 16 passed |
| Mocked end-to-end initial/ranking/context/scenario/instantiate/validation | Pass |
| S-CGF strict threshold and empty-context rewrite with mock embeddings/NLI | Pass |
| Third repair followed by final assessment; static-failure branch | Pass |
| Explicit column import, scenario list preservation, Python suite export | Pass |
| Original V3 mutation generation on the synthetic fixture | Pass |
| Disjoint ranking pool construction | Pass |
| Offline MS/FAR classification using the original limited literal-replay worker and a synthetic function | Pass |
| Integrated per-dataset/operator summary plumbing using literal-replay test substitution | Pass |
| Real pytest, coverage, radon, live GPT/DeepSeek, real transformer/NLI weights, all benchmark datasets, and real-project execution | Not run / unavailable here |

These are functional checks, not empirical results or semantic-fidelity evidence. User must install the appropriate extras, verify model checkpoints/endpoints and run the actual CLI on the server. No live API charges and no change to original experiment data. Original repository files remain unchanged. A new distribution is supplied for manual upload.
