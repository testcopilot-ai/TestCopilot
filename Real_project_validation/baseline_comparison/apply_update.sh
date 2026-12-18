#!/usr/bin/env bash
# Apply the verified evidence package to a local clone; never push automatically.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${1:?Usage: bash apply_update.sh /path/to/TestCopilot}"
cd "$repo"
git rev-parse --show-toplevel >/dev/null
remote="$(git remote get-url origin)"
case "$remote" in *github.com[:/]testcopilot-ai/TestCopilot|*github.com[:/]testcopilot-ai/TestCopilot.git) ;; *) echo "Unexpected repository origin: $remote"; exit 1;; esac
if [ -n "$(git status --porcelain)" ]; then
  echo 'Working tree is not clean. Commit or stash your existing changes before applying this package.'
  exit 1
fi
rel=Real_project_validation/baseline_comparison/final50_recovery_20261218
if [ -e "$rel" ]; then
  echo "Destination already exists: $rel. Refusing to overwrite."
  exit 1
fi
mkdir -p "$(dirname "$rel")"
cp -a "$here/$rel" "$rel"
(cd "$rel" && sha256sum -c SHA256SUMS)
python - <<'PY'
from pathlib import Path
# Historical pilot records remain intact; link readers to the newer result.
notes={
 'Real_project_validation/README.md':'baseline_comparison/final50_recovery_20261218/README.md',
 'Real_project_validation/AutoCodeRover/README.md':'../baseline_comparison/final50_recovery_20261218/README.md',
 'Real_project_validation/selection/candidate_pool_summary.md':'../baseline_comparison/final50_recovery_20261218/README.md',
 'Real_project_validation/baseline_comparison/README.md':'final50_recovery_20261218/README.md',
}
for name,link in notes.items():
 p=Path(name)
 if not p.is_file():
  continue
 s=p.read_text(encoding='utf-8')
 note='> **Update (18 December 2026):** The [final matched 50-task ACR comparison]('+link+') reports the latest observed strict-suite results (TestCopilot 20/50; adapted AutoCodeRover 2/50) with paired statistics and recovery evidence. Earlier pilot results below are historical and should not be substituted for this comparison.\n\n'
 if 'final50_recovery_20261218/README.md' not in s:
  p.write_text(note+s,encoding='utf-8')
PY
git status --short
echo 'Update prepared locally. Review the changes, then commit and push using your GitHub credentials.'
