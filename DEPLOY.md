# GitHub Deployment Instructions

## Quick Deploy

```bash
cd /Users/arians/Desktop/LLM

# Initialize Git repository
git init

# Add all files (respects .gitignore)
git add .

# Commit
git commit -m "Initial commit: Lit Assistant RAG project"

# Create repository on GitHub (via web or CLI)
# Then add remote and push:
git remote add origin https://github.com/salehiarian/lit-review-assistant.git
git branch -M main
git push -u origin main
```

## Using GitHub CLI (gh)

```bash
cd /Users/arians/Desktop/LLM

# Initialize repo
git init
git add .
git commit -m "Initial commit: Lit Assistant RAG project"

# Create GitHub repo and push (one command)
gh repo create lit-review-assistant --public --source=. --remote=origin --push
```

## What Gets Deployed

✅ **Included:**

- Source code (`src/lit_assistant/`)
- Tests (`tests/`)
- Examples (`examples/`)
- Configuration (`pyproject.toml`, `README.md`)
- Documentation (`docs/`, `EVAL_SUMMARY.md`)

❌ **Excluded (via .gitignore):**

- Virtual environments (`.venv/`)
- Python cache (`__pycache__/`)
- PDF data files (`data/papers/`, `*.pdf`)
- Vector stores (`*.jsonl`)
- IDE settings (`.vscode/`, `.idea/`)
- Temporary files (`all-code.txt`, logs, etc.)

## Post-Deploy

After pushing, configure GitHub Actions:

- Workflows in `.github/workflows/` will run automatically
- Tests run on Python 3.10-3.13 for each push/PR
- No secrets needed for basic tests (OpenAI tests are optional)
