# Implementation and architecture

## Module mapping

| Manuscript component | Installed implementation | Technology |
|---|---|---|
| Task input | protocol/io.py, CLI import-data/prepare | CSV/JSON/JSONL/XLSX, ID verification, AST signature parsing |
| Initial test generation | protocol/generation.py, Generator.initial | explicit LLM chat-completions request, requirement and signature only |
| Initial-test ranking | protocol/generation.py, selection | static Python AST/signature checking; non-oracle control or supplementary offline mutation/coverage ranking |
| Contextual synthesis | context.py, SCGF | LLM candidates and g_t, BM25 + SentenceTransformer cosine, critic, DeBERTa-v3 NLI, empty-context query rewriting |
| Scenario generation | protocol/generation.py, Generator.scenarios | LLM, requirement plus representative example and heuristic cue context |
| Scenario-based test generation | protocol/generation.py, Generator.instantiate | LLM, scenarios plus original task context, standalone pytest |
| StaticCheck | protocol/refinement.py, static_check | Python AST and compilation; target name/call/signature checks |
| Validation Module | protocol/refinement.py, process + validation_result | LLM-assisted read-only V1–V7 JSON evaluation; deterministic rule for verdict |
| Repair Module | protocol/refinement.py, process | LLM using requirements, signature, scenarios, test and static/validation feedback; bounded corrections and revalidation |
| Mutation generation | upstream/mutation_audit_v3.py, candidates | original operator logic; compilation, source-duplicate and unchanged executable-AST filtering |
| Offline metrics | protocol/evaluation.py, worker.py | subprocess execution, pytest JUnit XML, branch/statement coverage, matched case IDs, macro/pooled MS/FAR |
| Repository-level validation | upstream real-project adapters | original issue context, repository worktrees, project-specific command runners |
| Interface | cli.py + pyproject.toml | argparse, installable console entry point, JSON config, stage files, CLI subcommands |

## Cross-module data flow

```
(r, m) --> initial generation --> candidates --> offline ranking --> representative
  |                                              ^ optional reference/ranking mutants
  +--> S-CGF (context pool -> BM25/cos -> g_t -> critic -> NLI -> rewrite as needed)
                           |
                           +--> scenario generation (r, m, representative, context)
                                     |
                                     +--> scenario-based tests t
                                            |
                                            +--> StaticCheck(t,m)
                                                    | OK
                                                    +--> Validation(r,m,s,t)
                                                            |
                                               FAIL --> Repair(r,m,s,t,fb_s,fb_v,k)
                                                            |
                                                            +--> recheck (max 3 repairs)
                                               PASS --> retained suite
                                                            |
                                             offline reference + evaluation mutants --> metrics
```

The function-level LLM pipeline does not receive reference code, mutant source or execution outcomes as explicit prompt fields. The loader projects input columns and blocks obvious embedded source/outcome markers; it cannot detect all concealed code or information in arbitrary natural-language text. The scenario-derived test and scenarios convey indirect effects of oracle-informed ranking when used. Real-project workflow is separate.

### Validation

V1 method signature, V2 Python syntax, V3 meaningful assertions, V4 dependencies/imports, V5 safety/determinism, V6 requirement/scenario consistency, V7 resource compliance. The JSON schema requires seven binary criteria and PASS if and only if all are one. Static failure skips the semantic call and supplies static feedback to repair. Each repair is followed by static and semantic assessment, including after the third repair. Final unsuccessful candidate and reason are retained in the audit; only PASS candidates enter retained-only output. This is not an independent formal oracle or guarantee of safety/determinism. User review remains necessary.

### S-CGF

This CLI explicitly implements the revised pseudocode: initial analogous cues, normalized BM25/cosine selection, initial output g_0, critic on (q,g_{t-1}), strict threshold exit, DeBERTa NLI contradiction pruning, query rewriting and candidate regeneration if empty, g_t generated against the original query, and return of the current refined context. It does not return g_t as the context. At the iteration cap the new context may not have received a subsequent critic evaluation; this follows the pseudocode. Checkpoint IDs and candidate counts are configurable. This implementation is newly packaged from the manuscript and supplementary code; it is not recovered evidence of exact historical S-CGF invocations. The original pilot cue-only synthesis is explicit in `context_mode: pilot`.

### Execution and accounting

Offline references and mutants are deliberately separate files. SHA-256 verifies archived identity where supplied. The evaluator reports undefined MS for invalid reference suites and undefined FAR for no matched mutant failures. Equivalent mutants are not independently assessed or manually excluded. Generation counts come from the new mutant manifest; if only a retained archive is available, omitted original generation attempts cannot be reconstructed. The integrated paired evaluator and original V3 target-call-aware audit are distinct; use the V3 adapter when reproducing its own accounting protocol. No claim is made that the CLI recovers the original SOTA metrics. Use the original frozen archived evidence for historical results.

## Source provenance

Repository: https://github.com/testcopilot-ai/TestCopilot

The repository was inspected at main commit `737516bfbda2ff7fe4d1b872d210993ac0426d96` (tree `c9f0f184ad01a59f972a8d757267df2ac486fd04`). Source portions are also taken from the existing supplementary package `Reviewer2_Isolation_HE_MBPP.zip`, protocol files. Repository scripts are packaged under `upstream/` to preserve their native research paths. The placeholder key in legacy scenario generation was converted to an environment variable; the exact original model defaults are otherwise not silently replaced. Earlier code exposing source or runtime feedback in function-level prompts is not the default or exposed as an isolated path. Original repo datasets, logs, baselines and result tables are not copied into this CLI distribution.

The following are new deployment code: console packaging, config handling, input projection/import/export, role-specific HTTP routing/logging, manuscript-aligned S-CGF, command orchestration, combined per-dataset reporting, example fixtures, documentation and tests. Existing supplementary code was adapted minimally for the richer fields, XLSX support, logs and final failed candidate preservation. The sample tasks and mock outputs are explicitly synthetic, not research evidence. Full test datasets and endpoints stay on the user's server/GitHub replication package.

The source records in SOURCE_MANIFEST.json document packaged file hashes and source origins. The project name/version are new deployment identifiers.
