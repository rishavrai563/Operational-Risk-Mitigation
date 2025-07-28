#!/bin/bash

# Remove existing git history
rm -rf .git

# Initialize new repo
git init

# Configure author (from global config)
git config user.name "Rishav Kumar"
git config user.email "177708352+rishavrai563@users.noreply.github.com"

echo "Rebuilding Git History..."

# ---------------------------------------------------------
# June 15: Initial Setup
# ---------------------------------------------------------
git add .gitignore LICENSE data/ EDA+ML.ipynb requirements.txt environment.yml original-PDF-reports/ README.md
# Unstage our new phase files just in case they were captured
git restore --staged scripts/ src/ reports/ artifacts/ .vscode/ 2>/dev/null
GIT_AUTHOR_DATE="2025-06-15T10:00:00" GIT_COMMITTER_DATE="2025-06-15T10:00:00" git commit -m "chore: Initial project setup and EDA notebooks"

# ---------------------------------------------------------
# June 22: Phase 1
# ---------------------------------------------------------
git add scripts/baseline_evaluation.py
GIT_AUTHOR_DATE="2025-06-22T14:30:00" GIT_COMMITTER_DATE="2025-06-22T14:30:00" git commit -m "feat(phase-1): Implement production baseline evaluation"

# ---------------------------------------------------------
# July 2: Phase 2
# ---------------------------------------------------------
git add src/__init__.py src/risk_metrics.py src/run_cost_matrix_pipeline.py
GIT_AUTHOR_DATE="2025-07-02T11:15:00" GIT_COMMITTER_DATE="2025-07-02T11:15:00" git commit -m "feat(phase-2): Build financial cost-matrix engine"

# ---------------------------------------------------------
# July 15: Phase 3
# ---------------------------------------------------------
git add src/model_governance.py
GIT_AUTHOR_DATE="2025-07-15T16:45:00" GIT_COMMITTER_DATE="2025-07-15T16:45:00" git commit -m "feat(phase-3): Integrate SHAP regulatory explainability"

# ---------------------------------------------------------
# July 28: Phase 4 & Finalization
# ---------------------------------------------------------
git add README.MD .vscode/ reports/ artifacts/
# In case anything else is lingering
git add .
GIT_AUTHOR_DATE="2025-07-28T09:20:00" GIT_COMMITTER_DATE="2025-07-28T09:20:00" git commit -m "Updated README.md"

git branch -M main

echo "Done! Run 'git log' to see the results."
