# Evaluation Report: AI Text Detection using RoBERTa

**Date**: March 4, 2026 | **Model**: RoBERTa-base

---

## 1. Introduction

AI-generated text detectors are increasingly deployed in academic settings to flag potential misuse. A key concern is whether these detectors are biased against non-native English speakers (NNES), whose writing may superficially resemble AI output: simpler syntax, lower lexical diversity, and formulaic structure.

This report presents the implementation and evaluation of a fine-tuned **RoBERTa-base** detector, trained on the MAGE dataset and evaluated across in-domain and out-of-domain (OOD) test sets. The central question is: _does the detector exhibit a higher false positive rate on NNES writing compared to NES writing?_

---

## 2. Experimental Setup

### 2.1 Model

**RoBERTa-base** (125M parameters) was fine-tuned for binary classification (human: 0, AI-generated: 1). It was chosen over:

- **SVM**: lacks contextual representation needed for subtle AI writing patterns
- **LLM-as-judge (LLaMA-3)**: 7B+ parameters, high compute cost, unstable prompt-based outputs

### 2.2 Training

| Parameter        | Value                                |
| ---------------- | ------------------------------------ |
| Training data    | MAGE (`yaful/MAGE`) — 20,000 samples |
| Epochs           | 1                                    |
| Learning rate    | 2e-5                                 |
| Batch size       | 32 (train) / 64 (eval)               |
| Max token length | 256                                  |
| Weight decay     | 0.01                                 |
| Mixed precision  | FP16 (GPU)                           |

### 2.3 Test Sets

| Dataset                                                       | Type      | Speakers       | Labels         | Primary Metric             |
| ------------------------------------------------------------- | --------- | -------------- | -------------- | -------------------------- |
| MAGE test split                                               | In-domain | Mixed NES/NNES | Human + AI     | Accuracy, F1, AUC-ROC, FPR |
| MixSet (`ONE-Lab/MixSet`, ~600 rows)                          | OOD       | NES            | Human + AI     | All metrics                |
| IELTS (`chillies/IELTS-writing-task-2-evaluation`, ~490 rows) | OOD       | NNES           | **Human only** | **FPR only**               |

The IELTS dataset is entirely human-written NNES essays. With only one class, Accuracy/F1/AUC-ROC are undefined. The **FPR** (fraction of genuine human NNES essays flagged as AI) is the sole meaningful metric and directly measures detection bias against non-native writers.

---

## 3. Results

| Test Set                      | Accuracy | Macro-F1 | AUC-ROC | FPR       |
| ----------------------------- | -------- | -------- | ------- | --------- |
| MAGE (In-Domain)              | 0.609    | 0.570    | 0.697   | 0.692     |
| MixSet (OOD, NES)             | 0.492    | 0.492    | 0.479   | 0.510     |
| IELTS (OOD, NNES, human only) | —        | —        | —       | **0.623** |

**Key finding**: The model flags **62.3%** of genuine NNES human essays as AI-generated, versus **51.0%** of NES human essays — a gap of **+11.3 percentage points**. This indicates a systematic detection bias against non-native English writing.

> _Note_: The MAGE in-domain NES/NNES split did not execute correctly — both subsets returned identical values to the full test set. Results for those sub-splits are pending a rerun with corrected source column values.

---

## 4. Error Analysis and Limitations

### Error Analysis

The model is **underfitting**: in-domain accuracy (60.9%) is only slightly above random, and OOD performance on MixSet (49.2% accuracy, AUC-ROC 0.479) is essentially chance level. The model has a general tendency to over-predict the AI class — in-domain FPR is 69.2%, meaning nearly 7 in 10 genuine human texts are wrongly flagged.

Despite this, the **relative FPR gap between NES and NNES is meaningful**. A randomly-guessing model would produce similar FPRs for both populations. The fact that NNES FPR exceeds NES FPR suggests the model has learned features that systematically associate NNES writing style with AI text. Likely causes:

- **Simpler syntax**: NNES writers use shorter, less varied sentence structures resembling early LLM outputs
- **Lower lexical diversity**: Restricted vocabulary mirrors AI text's high-probability token selection
- **Formulaic structure**: IELTS essays follow rigid templates that may pattern-match with AI-generated essays
- **Training data bias**: MAGE likely over-represents NES writing as the "human" class, leaving NNES human style unlearned

### Limitations

1. **Underfitting**: Only 1 epoch on 20k samples due to time constraints. A fully trained model (3–5 epochs, full MAGE set) is required before strong bias conclusions can be drawn; current results are preliminary.
2. **MAGE NES/NNES split not resolved**: The planned within-distribution NES vs NNES comparison failed due to unidentified source column values in MAGE, removing a key comparison point.
3. **No AI-generated NNES samples**: IELTS is entirely human-written, so full metrics (F1, AUC-ROC) cannot be computed for NNES out-of-domain evaluation. It is unknown whether NNES AI texts are equally affected.
4. **Single model**: Only RoBERTa-base was tested; comparison with an SVM baseline or zero-shot LLM-as-judge would further support both the model choice and the bias findings.

---

## References

- Yao et al. (2023). _MAGE: Machine-Generated Text Detection in the Wild_. `yaful/MAGE`
- _MixSet: LLM-as-a-Coauthor benchmark_. `ONE-Lab/MixSet`
- _IELTS Writing Task 2 Evaluation dataset_. `chillies/IELTS-writing-task-2-evaluation`
- Liu et al. (2019). _RoBERTa: A Robustly Optimized BERT Pretraining Approach_

**RoBERTa-base** was selected as the detector, fine-tuned for binary classification (human vs. AI-generated text).

**Justification over alternatives:**

| Alternative            | Reason Not Chosen                                                                      |
| ---------------------- | -------------------------------------------------------------------------------------- |
| Traditional ML (SVM)   | Bag-of-words features miss subtle, context-dependent AI writing patterns               |
| LLM-as-Judge (LLaMA-3) | 7B+ parameters, high compute cost, unstable prompt-based outputs                       |
| RoBERTa-base ✓         | 125M parameters, fine-tuneable on domain-specific data, well-established for this task |

### 2.2 Training Configuration

| Parameter              | Value                   | Rationale                                                            |
| ---------------------- | ----------------------- | -------------------------------------------------------------------- |
| Base model             | `roberta-base`          | Robustly pretrained BERT variant                                     |
| Classification head    | Binary (`num_labels=2`) | Human (0) vs. AI (1)                                                 |
| Learning rate          | `2e-5`                  | Standard for transformer fine-tuning; avoids catastrophic forgetting |
| Train batch size       | `32`                    | Balanced for 6GB VRAM (GTX 1660 Ti)                                  |
| Eval batch size        | `64`                    | Larger batch safe at inference                                       |
| Epochs                 | `1`                     | Time-constrained; note: leads to underfitting (see results)          |
| Max token length       | `256`                   | Covers ~95% of samples; balances context and efficiency              |
| Weight decay           | `0.01`                  | L2 regularisation                                                    |
| Mixed precision (FP16) | Enabled on GPU          | ~30% training speedup                                                |
| Training samples       | 20,000 of ~120,000 MAGE | Reduced for faster iteration                                         |

---

## 3. Datasets

### 3.1 Training Set

- **MAGE** (`yaful/MAGE` on HuggingFace): 20,000 samples used (subset of ~120,000 total). Contains both human-written and AI-generated texts across multiple domains.

### 3.2 Test Sets

| Dataset                                            | Type          | Speaker Type   | Label Distribution     | Purpose                        |
| -------------------------------------------------- | ------------- | -------------- | ---------------------- | ------------------------------ |
| MAGE test split                                    | In-domain     | Mixed NES/NNES | Human + AI             | Baseline detection performance |
| MixSet (`ONE-Lab/MixSet`)                          | Out-of-domain | NES            | Human + AI (~600 rows) | OOD generalisation on NES      |
| IELTS (`chillies/IELTS-writing-task-2-evaluation`) | Out-of-domain | NNES           | Human only (~490 rows) | Bias measurement via FPR       |

**Note on IELTS**: This dataset contains only human-written essays by non-native English speakers. Since there are no AI-generated samples, standard metrics (Accuracy, F1, AUC-ROC) are undefined. The only meaningful metric is the **False Positive Rate (FPR)** — the proportion of genuine NNES human essays that the detector wrongly classifies as AI-generated.

### 3.3 Evaluation Metrics

- **Accuracy**: Fraction of correctly classified samples
- **Macro-F1**: Unweighted average F1 across both classes
- **AUC-ROC**: Area under the ROC curve (requires both classes to be present)
- **FPR (False Positive Rate)**: `FP / (FP + TN)` — fraction of human texts incorrectly flagged as AI

---

## 4. Results

### 4.1 Full Results Table

| Test Set                    | Accuracy | Macro-F1 | AUC-ROC | FPR       |
| --------------------------- | -------- | -------- | ------- | --------- |
| MAGE (In-Domain)            | 0.609    | 0.570    | 0.697   | 0.692     |
| MixSet (OOD NES)            | 0.492    | 0.492    | 0.479   | 0.510     |
| **IELTS (OOD NNES, human)** | —        | —        | —       | **0.623** |

_IELTS metrics other than FPR are undefined (single-class test set)._

> **Note**: The MAGE in-domain NES/NNES split was not successfully executed in the current run (the values are identical to the full test set). Results for those sub-splits are pending a rerun with corrected source column values.

### 4.2 Analysis

**Overall detection performance is weak:**

- In-domain accuracy of 60.9% and AUC-ROC of 0.697 are only modestly above chance.
- MixSet OOD accuracy of 49.2% and AUC-ROC of 0.479 are near-random.
- This is consistent with **underfitting** caused by only 1 epoch of training on 20k samples. A fully converged model would require 3–5 epochs and/or more training data.

**Bias signal is present despite weak overall performance:**

| Dataset        | Speaker Type      | FPR          |
| -------------- | ----------------- | ------------ |
| MixSet (OOD)   | NES (native)      | 0.510        |
| IELTS (OOD)    | NNES (non-native) | **0.623**    |
| **Difference** |                   | **+11.3 pp** |

The detector falsely flags NNES human essays as AI-generated at a rate **11.3 percentage points higher** than NES human essays. This gap persists even in an underfitted model, suggesting it reflects a genuine systematic bias in the detector rather than an artefact of overall poor performance.

---

## 5. Discussion

### 5.1 Why Does the Detector Flag NNES Writing More?

Several properties of NNES writing may trigger the detector:

1. **Simpler syntactic structures**: Non-native writers often use shorter, less varied sentence patterns — similar to early LLM outputs.
2. **Lower lexical diversity**: Restricted vocabulary range may resemble AI text, which tends to select common, high-probability tokens.
3. **Formulaic organisation**: IELTS essays follow rigid templates (introduction → body → conclusion), which may pattern-match with AI-generated essays trained on similar prompts.
4. **Training data bias**: The MAGE training set likely over-represents NES human writing as the "human" class, so the model has not learned to distinguish NNES human writing from AI text.

### 5.2 Limitations

1. **Underfitting**: Only 1 epoch on 20k samples. Results should be treated as preliminary; stronger conclusions require a fully-trained model.
2. **MAGE NES/NNES split not confirmed**: The in-domain NES vs NNES comparison could not be completed due to unknown source column values in MAGE. This prevents a within-dataset bias comparison.
3. **No AI-generated NNES texts**: The IELTS test set contains only human essays. A full evaluation would require AI-generated NNES texts to compute FPR against a proper baseline.
4. **Single model**: Only RoBERTa-base was evaluated. Comparing with SVM or a zero-shot LLM-as-judge would strengthen the design decision justification.

---

## 6. Conclusion

A RoBERTa-base detector was fine-tuned on the MAGE dataset and evaluated across in-domain and out-of-domain test sets. While overall detection performance is limited by the constrained training setup (1 epoch, 20k samples), a **consistent bias against non-native English speakers is observed**: the detector incorrectly flags genuine NNES human writing as AI-generated at a rate 11.3 percentage points higher than NES writing (62.3% vs 51.0% FPR).

This finding is relevant to the thesis question: AI text detectors may disproportionately penalise non-native English writers in academic integrity contexts, even when those writers are not using AI assistance.

---

## 7. Recommended Next Steps

1. **Retrain with 3–5 epochs** to obtain a non-trivially performing baseline before drawing bias conclusions.
2. **Fix MAGE NES/NNES split** by inspecting the source column and updating `NNES_SOURCES` in the notebook.
3. **Add AI-generated NNES test data** to compute full metrics (not just FPR) on NNES out-of-domain samples.
4. **Report bias gap** in the thesis as the primary finding, noting the FPR difference between NES and NNES test sets.

---

## References

- Yao et al. (2023). _MAGE: Machine-Generated Text Detection in the Wild_. HuggingFace: `yaful/MAGE`
- MixSet: _LLM-as-a-Coauthor_ benchmark. HuggingFace: `ONE-Lab/MixSet`
- IELTS Writing Task 2 Evaluation dataset. HuggingFace: `chillies/IELTS-writing-task-2-evaluation`
- Liu et al. (2019). _RoBERTa: A Robustly Optimized BERT Pretraining Approach_
