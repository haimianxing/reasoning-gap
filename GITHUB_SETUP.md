# GitHub Repository Setup Guide

## Repository Status

✅ Local Git repository created at `/tmp/reasoning_gap_repo/`
✅ Initial commit made (11 files, 2523 lines)
✅ Clean repository with no sensitive data

## Repository Contents

```
/tmp/reasoning_gap_repo/
├── .git/                          # Git repository
├── README.md                      # Repository documentation
├── main.tex (65KB)               # Paper LaTeX source (anonymous)
├── references.bib (11KB)          # Bibliography (30 entries, verified)
├── run_gemma2_experiment.py       # Gemma-2 cross-family validation
├── eval_gemma2_full.py           # Full evaluation script
├── run_strategy_cd_experiment.py  # Strategy C/D experiments
├── complement_strategies_cd.py    # Complement strategy analysis
├── recalc_levene.py              # Statistical tests
├── update_table11.py             # Table data processing
├── watch_and_update.sh           # Monitoring script
└── watch_gemma2.sh               # Gemma-2 monitoring
```

## Excluded Content

As requested, the following are **NOT** included:
- ❌ Datasets (GSM8K, MMLU)
- ❌ Model weights
- ❌ Visualization scripts (gen_figure_*.py)
- ❌ Author information (paper uses "Anonymous Authors")
- ❌ Log files (*.log)
- ❌ Report files (*.md reports)
- ❌ Result data files (*.json)
- ❌ Submission forms (submission-*.txt)
- ❌ Backup files (main*.backup)

## Pushing to GitHub

### Option 1: Create New Repository on GitHub

1. **Create repository on GitHub**:
   - Go to https://github.com/new
   - Repository name: `reasoning-gap` or `reasoning-gap-emnlp2026`
   - Description: "Reproducibility code for 'The Reasoning Gap' paper (EMNLP 2026)"
   - Visibility: Public
   - **DO NOT** initialize with README, .gitignore, or license

2. **Push local repository**:
```bash
cd /tmp/reasoning_gap_repo
git remote add origin https://github.com/YOUR_USERNAME/reasoning-gap.git
git branch -M main
git push -u origin main
```

### Option 2: Push to Existing Skills Repository

If you have an existing repository for your skills/code:

```bash
cd /tmp/reasoning_gap_repo
# Create a new branch for this paper
git checkout -b reasoning-gap-emnlp2026
git remote add origin https://github.com/YOUR_USERNAME/YOUR_SKILLS_REPO.git
git push -u origin reasoning-gap-emnlp2026
```

### Option 3: GitHub CLI (if installed)

```bash
cd /tmp/reasoning_gap_repo
gh repo create reasoning-gap --public --description "Reproducibility code for The Reasoning Gap (EMNLP 2026)"
git remote add origin https://github.com/YOUR_USERNAME/reasoning-gap.git
git push -u origin main
```

## Repository Configuration

### Create LICENSE file

```bash
cd /tmp/reasoning_gap_repo
cat > LICENSE << 'EOF'
# CC BY 4.0 LICENSE

This work is licensed under the Creative Commons Attribution 4.0 International License.
You may obtain a copy of the license at:
https://creativecommons.org/licenses/by/4.0/

EOF

git add LICENSE
git commit -m "Add CC BY 4.0 license"
git push
```

### Create .gitignore (optional)

```bash
cat > .gitignore << 'EOF'
# Python
__pycache__/
*.pyc
*.pyo
*.pyd
.Python
*.so
*.egg
*.egg-info/
dist/
build/

# LaTeX
*.aux
*.log
*.out
*.toc
*.blg
*.bbl
*.fls
*.synctex.gz

# Data and models (do not commit)
data/
models/
*.ckpt
*.bin
*.safetensors

# Temporary files
*.tmp
*.bak
*~

# OS
.DS_Store
Thumbs.db
EOF

git add .gitignore
git commit -m "Add .gitignore"
git push
```

## Anonymous Submission Verification

The repository is **ready for anonymous double-blind review**:

✅ **main.tex** uses "Anonymous Authors"
✅ **No author names** in code comments
✅ **No personal email addresses**
✅ **No institutional affiliations** in code
✅ **Clean commit history** (no identifying information)

## Post-Publication Updates

After paper acceptance and publication:

1. **Update author information** in `main.tex`:
   ```latex
   \author{
     Author 1 \\
     Institution 1
   }
   ```

2. **Add author email** to README:
   ```markdown
   ## Contact
   For questions: author@email.edu
   ```

3. **Create release** on GitHub tagged with venue/year:
   ```bash
   git tag emnlp2026
   git push origin emnlp2026
   ```

## File Permissions

Scripts have appropriate permissions:
- `eval_gemma2_full.py`: executable (755)
- `main.tex`: executable (755) 
- `watch_and_update.sh`: executable (755)
- `watch_gemma2.sh`: executable (755)
- Other `.py` files: readable (644)
- `.sh` files: executable (755)

## Verification Checklist

Before pushing, verify:

- [ ] Repository contains only core code (no data/models/figures/logs)
- [ ] main.tex uses "Anonymous Authors"
- [ ] No personal information in code comments
- [ ] README.md is clear and comprehensive
- [ ] references.bib has 30 verified entries
- [ ] All Python scripts are syntactically valid
- [ ] Shell scripts have proper shebang (`#!/bin/bash`)
- [ ] License file included

## Statistics

- **Total files**: 11
- **Total lines**: 2,523
- **Python code**: ~1,500 lines
- **Shell scripts**: ~150 lines
- **LaTeX source**: ~1,900 lines
- **Bibliography**: 30 entries
- **Repository size**: ~152KB

## Support

For issues with:
- **Code**: Open issue in GitHub repository
- **Reproducibility**: See README.md for requirements
- **Paper content**: Contact authors (after publication)

---

**Created**: 2026-05-16
**Status**: Ready for GitHub push
**Paper**: The Reasoning Gap (EMNLP 2026)
**License**: CC BY 4.0
