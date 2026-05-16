# The Reasoning Gap: Reproducibility Repository

This repository contains the core code for reproducing the experiments in "The Reasoning Gap: Diagnosing and Bridging LLM Reasoning Failures in Underrepresented Languages" (EMNLP 2026).

## Paper

**Title**: The Reasoning Gap: Diagnosing and Bridging LLM Reasoning Failures in Underrepresented Languages

**Abstract**: We identify a fundamental asymmetry in multilingual LLMs: reasoning and knowledge degrade at vastly different rates across languages, and this gap is repairable. We introduce the Within-Language Gap (WL-Gap) diagnostic across 11 languages, 3 resource tiers, and 6 model configurations.

## Repository Structure

```
.
├── README.md                     # This file
├── main.tex                      # Paper LaTeX source
├── references.bib                # Bibliography (30 entries)
├── run_gemma2_experiment.py      # Gemma-2 cross-family validation
├── eval_gemma2_full.py          # Full evaluation script
├── run_strategy_cd_experiment.py # Strategy C/D experiments
├── complement_strategies_cd.py   # Complement strategy analysis
├── recalc_levene.py             # Statistical tests (Levene, McNemar)
├── update_table11.py            # Table data processing
├── watch_and_update.sh          # Experiment monitoring script
└── watch_gemma2.sh              # Gemma-2 experiment monitoring
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- datasets
- numpy, scipy, pandas
- LaTeX (for compiling paper)

## Core Experiments

### 1. WL-Gap Diagnostic (Main Results)
See Section 3 in the paper for methodology.

### 2. Six-Layer Probing
See Section 4.2-4.3 for methodology.

### 3. Layer-Specific LoRA Intervention
See Section 4.5 for methodology.
- Target layers: L17-24
- LoRA config: rank=16, α=32, dropout=0.05
- Learning rate: 2e-4

### 4. Cross-Family Validation (Gemma-2)
See `run_gemma2_experiment.py` and Section 4.6.

## Datasets Used

- **GSM8K** (Cobbe et al., 2021): Mathematical reasoning
- **MMLU** (Hendrycks et al., 2021): General knowledge

Both datasets are publicly available and should be downloaded separately.

## Models Tested

1. LLaMA-3-8B-Instruct (meta-llama/Meta-Llama-3-8B-Instruct)
2. Qwen-2.5-7B-Instruct (Qwen/Qwen2.5-7B-Instruct)
3. Qwen-2.5-3B-Instruct (Qwen/Qwen2.5-3B-Instruct)
4. Qwen-2.5-7B-Base (Qwen/Qwen2.5-7B)
5. Qwen-2.5-3B-Base (Qwen/Qwen2.5-3B)
6. Gemma-2-2B-Instruct (google/gemma-2-2b-it)

Models are hosted on Hugging Face Hub and should be accessed with appropriate authentication.

## Key Findings

1. **Reasoning-Knowledge Decoupling**: 28× variance ratio (50.8pp vs 9pp, p=0.021)
2. **Script-Dependent Split**: CJK languages show 72pp peak-and-collapse at L24
3. **LoRA Intervention**: +30pp (Bengali), +37pp (Telugu), p<0.0001
4. **Resource Transfer**: ρ=-0.882, p=0.0003

## Citation

If you use this code or findings, please cite:

```bibtex
@inproceedings{reasoning_gap_2026,
  title={The Reasoning Gap: Diagnosing and Bridging LLM Reasoning Failures in Underrepresented Languages},
  author={Anonymous Authors},
  booktitle={Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year={2026}
}
```

## License

CC BY 4.0

## Contact

For questions about reproducibility, open an issue in this repository.

---

**Note**: This repository contains only core reproducibility code. Datasets, model weights, and visualization scripts are excluded as per submission requirements.
