# AI Text Detector (RoBERTa) for NNES Bias Evaluation

This project implements an AI-generated text detector using **RoBERTa-base** and evaluates performance across in-domain and out-of-domain datasets, with a focus on potential bias between native and non-native English writing.

## Task Scope

The detector is trained and evaluated according to the thesis task requirements:

- **Train set**: MAGE (HuggingFace)
- **Test sets**:
  - In-domain: MAGE test split
  - OOD NES: MixSet test split
  - OOD NNES: IELTS test split
- **Metrics**:
  - Accuracy
  - Macro-F1
  - AUC-ROC
  - FPR (False Positive Rate)

## Repository Structure

- `ai_text_detector.ipynb` - Main notebook (recommended workflow)
- `src/` - Script-based implementation (`train.py`, `data_loader.py`, etc.)
- `models/` - Saved model checkpoints and exported model
- `results/` - Evaluation JSON outputs
- `requirements.txt` - Legacy file (not authoritative for notebook setup)

## Recommended Workflow

Use the notebook:

1. Open `ai_text_detector.ipynb`
2. Run installation cell
3. Restart kernel
4. Run all remaining cells in order

The notebook includes:

- Data loading from HuggingFace
- Tokenization and preprocessing
- RoBERTa fine-tuning
- Evaluation on all required test sets
- JSON result export and summary table
- Design decision documentation

## Environment Setup

### Windows Local (NVIDIA GPU)

Use the install cell already included in the notebook:

```python
%pip install -q -U pip
%pip uninstall -y torch torchvision torchaudio
%pip install -q -U torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
%pip install -q -U \
	"numpy==1.26.4" \
	"transformers>=4.40,<5.0" \
	"datasets>=2.18,<4.0" \
	"scikit-learn>=1.4,<1.8" \
	"accelerate>=0.27,<2.0"
```

After install, restart kernel and verify:

```python
import torch
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
```

## Model & Training Configuration

- Base model: `roberta-base`
- Classification head: binary (`num_labels=2`)
- Max token length: `256`
- Learning rate: `2e-5`
- Train batch size: `32`
- Eval batch size: `64`
- Epochs: `1`
- Weight decay: `0.01`
- Mixed precision: enabled when CUDA is available
- Training subset: first `20,000` MAGE training samples (faster iteration)

## Evaluation Outputs

After running the notebook, outputs are generated as:

- Saved model: `models/roberta-ai-detector/`
- Evaluation report JSON: `results/evaluation_results.json`

The JSON contains:

| Key                       | Metrics                                                                          |
| ------------------------- | -------------------------------------------------------------------------------- |
| `mage_in_domain`          | `accuracy`, `macro_f1`, `auc_roc`, `fpr`                                         |
| `mage_in_domain_nes`      | `accuracy`, `macro_f1`, `auc_roc`, `fpr` (MAGE NES subset, if split succeeds)    |
| `mage_in_domain_nnes`     | `accuracy`, `macro_f1`, `auc_roc`, `fpr` (MAGE NNES subset, if split succeeds)   |
| `mixset_ood_nes`          | `accuracy`, `macro_f1`, `auc_roc`, `fpr`                                         |
| `ielts_ood_nnes_fpr_only` | `fpr` only — IELTS is all human-written (single class); AUC-ROC/F1 are undefined |

The IELTS FPR is the **primary bias metric**: it measures how often the detector falsely flags non-native English human writing as AI-generated.

## Reproducibility Notes

- Always restart kernel after package installation.
- Ensure the selected notebook kernel is the intended Python environment.
- If GPU is available but not used, verify CUDA-enabled PyTorch is installed and re-check `torch.cuda.is_available()`.

## References

- MAGE: Machine-generated Text Detection in the Wild
- MixSet: LLM-as-a-Coauthor benchmark
- IELTS Writing Task 2 Evaluation dataset
- GenAI Content Detection shared task context
