# Adaptive Context Selection for English-Hindi Chat Translation

**Author:** Vaibhav  
**Program:** UC Berkeley ML/AI Professional Certificate - Capstone Project  
**Date:** December 2025

---

## Executive Summary

Chat translation is different from sentence translation. Short messages often depend on earlier turns, but sending a fixed window of context (for example, always sending the last 3 turns) increases cost and latency and can also introduce noise. This project builds an adaptive system that decides, for each message, whether context is needed and which prior turns should be included, so we only pay for context when it helps.

**What I built**
- A **two-stage selector** in front of an English to Hindi translation model:
  - **Stage 1**: Logistic Regression predicts whether the current message needs any context.
  - **Stage 2**: Ridge Regression scores each prior turn for relevance and selects a compact subset.
- A translation step that generates the final English to Hindi output using Tower with the selected context.
- A quality estimation step that scores each translation using COMETKiwi for consistent evaluation across baselines and adaptive runs.
- A lightweight feature set (semantic similarity, lexical overlap, recency, pronoun/question signals) that makes the decision explainable and fast.

**What I found**
- The adaptive selector consistently **reduces context tokens** (measured as context word counts) while **maintaining or improving quality**, measured using COMETKiwi.
- Against a fixed 3-turn baseline:
  - On the 50-sample evaluation set used in the submission notebook: **41.8% fewer context tokens** with **+0.0093 COMETKiwi**.
  - On 10k strict-English Taskmaster: **57.1% fewer context tokens** with **+0.0107 COMETKiwi**.
  - On a 10k multi-source benchmark (PRESTO, Samvaad, X-RiSAWOZ): **42.2% fewer context tokens** with **+0.0161 COMETKiwi**.

This submission includes an executed notebook that reproduces the end-to-end pipeline on the 50-sample set, plus compact large-scale result artifacts for verification.

---

## Problem and Motivation

In real chat systems (customer support, assistants, task-oriented dialogs), messages like "When will it arrive?" or "Add that to my list" are ambiguous without earlier turns. Hindi translation is especially sensitive to missing antecedents because pronouns and agreement require context. At the same time, sending extra turns every time is expensive and sometimes harmful.

**Challenge**: Deciding dynamically, for each message, whether context is needed and which prior turns are relevant, without human annotation for every sample.

**Benefit**: Reduced token usage (lower cost and latency) while maintaining or improving translation quality, making chat translation more practical at scale.

**Goal**: For each message, select the smallest helpful context so that translation quality stays high while reducing tokens (as a proxy for cost and latency).

### Learning Type and Expected Outputs

This project uses **supervised learning** with two complementary models:

| Stage | Task Type | Model Output | Expected Prediction |
|-------|-----------|--------------|---------------------|
| **Stage 1** | Binary Classification | 0 or 1 | Whether the current message needs conversation context (yes/no) |
| **Stage 2** | Regression | Score 0.0-1.0 | Relevance score for each prior turn; turns above threshold are selected |

The final system output is a **context selection decision**: for each message, which (if any) prior turns to include in the translation prompt.

---

## Dataset

### Data sources used (project-wide)

This capstone pulls from multiple publicly available, chat-style datasets to cover different conversation styles and stress different context phenomena:

- **Taskmaster**: task-oriented dialogs (bookings, food ordering, customer support style turns). Link: [Taskmaster (Google Research Datasets)](https://github.com/google-research-datasets/Taskmaster)
- **PRESTO (English)**: large-scale task-oriented dialog data used to train the selector at scale. Link: [PRESTO](https://github.com/google-research-datasets/presto)
- **Samvaad**: conversational dialogs used for broader evaluation. Link: [Samvaad-Hi-v1 on Hugging Face](https://huggingface.co/datasets/sarvamai/samvaad-hi-v1)
- **X-RiSAWOZ**: cross-lingual / multi-domain dialogs used for broader evaluation. Link: [Stanford OVAL dialogues (X-RiSAWOZ)](https://github.com/stanford-oval/dialogues)

The final submission notebook is a demonstration-scale run on a small Taskmaster subset (see below), while the larger evaluations are summarized in the notebook and stored as supporting artifacts.

### Licensing and usage notes (important)

Licensing differs by dataset and version. This repository does **not** change the original licensing terms.

- **Dataset licenses**: For any reuse or redistribution, you should consult the official license/terms for each upstream dataset (Taskmaster, PRESTO, Samvaad, X-RiSAWOZ).
- **What is included here**: This submission folder includes a small, derived evaluation subset and derived metrics. It does **not** include full raw upstream datasets or model weights.

Quick links to official dataset pages (where licensing/terms are published):
- [Taskmaster (Google Research Datasets)](https://github.com/google-research-datasets/Taskmaster)
- [PRESTO](https://github.com/google-research-datasets/presto)
- [Samvaad-Hi-v1](https://huggingface.co/datasets/sarvamai/samvaad-hi-v1)
- [X-RiSAWOZ (Stanford OVAL dialogues)](https://github.com/stanford-oval/dialogues)

### Final dataset used for this submission (what the notebook reads)

The submission notebook reads:

- `data/validation_set_taskmaster_en_strict.json`

This file is a **50-sample** Taskmaster-based evaluation set in a JSON format designed for context-sensitive chat translation experiments. Each sample contains:

- **current message**: the English turn to translate (`source_text`)
- **short history**: up to the last 3 turns (`context`)
- **annotations/tags**: lightweight labels indicating why context may matter (for example, pronouns, ellipsis, entity coreference)

### EDA (what we check and visualize)

In the notebook EDA section we look at:

- **Turn statistics**: turn lengths and outliers
- **Context signals**: pronoun/question frequency and similarity distributions
- **Feature relationships**: correlation heatmap over key engineered features

All plots are shown inline and also saved under `outputs/figures/`.

**Feature correlations (quick sanity check for signal + redundancy)**:

![Feature correlations](outputs/figures/feature_correlations.png)

### Preprocessing and cleaning (what is done before modeling)

The notebook applies standard cleaning so that the modeling stages have consistent inputs:

- **Missing fields**: drop rows missing critical identifiers or the current text
- **Duplicates**: remove duplicate `(conversation_id, turn_id)` rows if present
- **Text normalization**: strip whitespace, compute `word_count` and `text_length`
- **Outliers**: flag extreme turn-length outliers (kept for analysis, not silently removed)

**Train/Test Split**:
- The notebook uses a **60/20/20 train/dev/test split** (stratified by `needs_context` when possible)
- Split is deterministic (fixed random seed) for reproducibility

**Feature Encoding**:
- **Binary features**: `has_pronoun`, `has_question`, `speaker_match` encoded as 0/1
- **Categorical features**: `speaker_role` (user/assistant) and `question_type` encoded as integers
- **Continuous features**: similarity scores, word counts, and position features used directly (no scaling needed for tree-based comparison models; linear models use sklearn defaults)

---

## Approach

### Why two stages?

Not every message needs context. A standalone request like "Show me Italian restaurants nearby" can be translated without history. But a follow-up like "What about that one?" requires knowing what "that one" refers to. The two-stage design reflects this:

1. **First, decide IF context is needed** (cheap binary check)
2. **Then, decide WHICH turns to include** (only when necessary)

This avoids wasting computation on irrelevant history and keeps the system efficient.

---

### Stage 1: Context-Needed Classifier

**Algorithm**: Logistic Regression with balanced class weights (selected after comparing against Random Forest and SVM algorithms)

**What it does**: Predicts whether the current message requires any conversation history to translate correctly.

**Training**: Uses a heuristic proxy label based on:
- Presence of pronouns (it, they, this, that, etc.)
- High semantic similarity to previous turns
- Question patterns that imply follow-up

**Performance** (held-out test set):
| Metric | Value |
|--------|-------|
| Accuracy | 90.0% |
| F1 Score | 94.1% |
| Precision | 100.0% |
| Recall | 88.9% |
| ROC-AUC | 88.9% |

**Top predictive features**: embedding_similarity, has_pronoun, tfidf_similarity

**Model Comparison**: Three classifiers were evaluated using 5-fold cross-validation:

| Model | CV Accuracy | CV F1 | Selection |
|-------|-------------|-------|-----------|
| Logistic Regression | 0.90 | 0.94 | **Selected** |
| Random Forest | 0.88 | 0.92 | - |
| SVM (RBF kernel) | 0.88 | 0.92 | - |

**Why Logistic Regression?** All three models performed comparably, but Logistic Regression was selected for its interpretability (feature coefficients show which signals matter most) and computational efficiency (fast inference, no ensemble overhead).

---

### Stage 2: Context Turn Selector

**Model**: Ridge Regression (selected after comparing against Lasso and Random Forest Regressor)

**What it does**: When Stage 1 predicts context is needed, Stage 2 scores each previous turn for relevance. Turns scoring above a threshold (0.3) are included in the translation prompt.

**Training**: Uses a weighted combination of similarity, recency, and pronoun-based boosts as the target score.

**Performance** (pairwise test set):
| Metric | Value |
|--------|-------|
| Selection F1 | 1.00 |
| RMSE | 0.0284 |
| R-squared | 0.9666 |

**Additional adjustments**:
- Small recency bias (prefer recent turns when scores are close)
- Pronoun/entity boost (upweight turns containing likely antecedents)

**Model Comparison**: Three regressors were evaluated using 5-fold cross-validation:

| Model | CV RMSE | CV R-squared | Selection |
|-------|---------|--------------|-----------|
| Ridge Regression | 0.028 | 0.97 | **Selected** |
| Lasso Regression | 0.029 | 0.96 | - |
| Random Forest Regressor | 0.031 | 0.95 | - |

**Why Ridge Regression?** Ridge achieved the lowest RMSE and highest R-squared. Its L2 regularization handles correlated features (like tfidf_similarity and bigram_overlap) better than Lasso's L1 penalty, and its linear form allows direct inspection of feature weights for debugging and interpretation.

---

### Feature Engineering (14 interpretable features)

The selector uses features designed to capture context dependency without requiring a large neural model:

**Semantic Similarity Features**
| Feature | Description |
|---------|-------------|
| `embedding_similarity` | Max cosine similarity between current turn and history (Sentence Transformers) |
| `tfidf_similarity` | Max TF-IDF cosine similarity with history turns |
| `bigram_overlap` | Jaccard similarity of bigram sets (captures phrase reuse) |

**Linguistic Features**
| Feature | Description |
|---------|-------------|
| `has_pronoun` | Contains pronouns like "it", "they", "this", "that", "he", "she" |
| `has_question` | Current turn is a question |
| `question_type` | Categorical: temporal, entity, yes/no, or other |
| `entity_count` | Number of named entities (spaCy NER) |

**Structural Features**
| Feature | Description |
|---------|-------------|
| `turn_position` | Normalized position in conversation (0 = first, 1 = last) |
| `history_length` | Number of previous turns available |
| `recency_score` | Inverse of history length (higher = shorter history) |
| `word_count` | Length of current message |
| `avg_history_length` | Average word count across history turns |
| `speaker_role` | Current speaker: user or assistant |
| `speaker_match` | Same speaker as previous turn (multi-part messages) |

**Why these features?**
- Pronouns and semantic similarity are the strongest signals for context dependency
- Structural features help calibrate: early turns rarely need context, late turns often do
- All features are fast to compute (milliseconds) and human-interpretable

---

### End-to-End Flow

For each new message to translate:

```
1. Extract features from current turn + conversation history
2. Stage 1: Predict needs_context (yes/no)
3. If no  -> translate with no context (0 tokens saved = max savings)
4. If yes -> Stage 2: Score each history turn
           -> Select turns above threshold
           -> Translate with selected context only
```

**Typical behavior**:
- About 35% of messages are predicted to need context (10K multi-domain: 35.45%)
- About 64.55% of messages use no-context in the 10K multi-domain run
- When context is needed, usually 1-2 turns are selected (not all 3)
- Average token savings: 42-62% vs always using 3 turns

---

## Experimental Setup

### Translation Model: Tower-7B

**Model**: Unbabel/TowerBase-7B-v0.1

Tower is a 7-billion parameter language model specifically fine-tuned for machine translation tasks. It was developed by Unbabel and released as part of their participation in WMT shared tasks.

**Why Tower?**
- Designed for MT (not general chat), so it follows translation instructions well
- Supports English-Hindi translation out of the box
- 7B parameters is large enough for quality but small enough to run on a single GPU
- Open weights allow local deployment without API costs

**Inference settings**:
| Parameter | Value |
|-----------|-------|
| Decoding | Beam search (num_beams=3) for pilot/stress tests; greedy for 10k scale |
| Max tokens | 80 new tokens |
| Precision | FP16 |
| Hardware | Single GPU (RTX 4090 or similar) |
| Throughput | Hardware and batch-size dependent (reported as approximate in pilot runs) |

**Prompt format**:
The model receives a prompt with optional context followed by the source text:
```
[Context (if any)]
Translate the following English text to Hindi:
{source_text}
```

---

### Quality Metric: COMETKiwi

**Model**: wmt23-cometkiwi-da-xl (Kiwi-XL)

COMETKiwi is a reference-free quality estimation model from Unbabel's COMET family. Unlike traditional MT metrics (BLEU, chrF) that require human reference translations, COMETKiwi scores translation quality using only the source and hypothesis.

**Why COMETKiwi?**
- No reference translations needed (essential for adaptive experiments where we generate new translations)
- Strong correlation with human judgments (validated on WMT shared tasks)
- Produces scores on a 0-1 scale that are comparable across samples
- Part of the same ecosystem as Tower, ensuring compatibility

**How we use it in this project**:
- We use COMETKiwi as a **consistent automatic metric** to compare fixed-context baselines vs the adaptive selector.
- It does not replace human evaluation, but it is a practical choice when reference translations are unavailable.

---

### Baselines

Fixed-window baselines that always include:
- `no_context` (0 turns) - translate current message alone
- `context_1` (1 turn) - include previous 1 turn
- `context_2` (2 turns) - include previous 2 turns
- `context_3` (3 turns) - include previous 3 turns (primary baseline)

The 3-turn baseline represents a common production default and is our main comparison point.

### Adaptive system
- Uses the two-stage selector to choose `adaptive_context`
- May select 0, 1, 2, or 3 turns depending on the message

### Token measure
Token usage is tracked as context word counts (whitespace-split). This is a simple proxy for actual model tokens and directly correlates with API cost and latency.

---

## Results (small and large evaluations)

Across evaluations, the adaptive system reduces context while keeping quality comparable or better than the fixed 3-turn baseline.

| Evaluation | Baseline (context_3) avg tokens | Adaptive avg tokens | Token reduction | Baseline COMETKiwi | Adaptive COMETKiwi | Delta |
|---|---:|---:|---:|---:|---:|---:|
| 50-sample strict-English (TASKMASTER) | 32.04 | 18.66 | 41.8% | 0.5417 | 0.5510 | +0.0093 |
| 10k strict-English (TASKMASTER) | 32.65 | 14.02 | 57.1% | 0.5406 | 0.5512 | +0.0107 |
| 10k large-scale benchmark (PRESTO, Samvaad, X-RiSAWOZ) | 97.59 | 56.42 | 42.2% | 0.5605 | 0.5766 | +0.0161 |

Notes:
- The 10k benchmarks provide high confidence that the effect is not a small-sample artifact.
- The quality improvements are modest in absolute terms, but are achieved while reducing a large amount of context, which is valuable in production.

This chart summarizes the adaptive selector's advantage: fewer tokens and more wins versus the fixed 3-turn baseline.

![Adaptive Wins: Token Savings + Quality](outputs/figures/adaptive_wins_comparison.png)

---

## Qualitative Examples (what the selector does well)

Common patterns where adaptive selection helps:
- **Pronoun follow-ups**: "When will it arrive?" becomes clearer when the relevant order message is included.
- **List or entity references**: "Add that to my list" requires the list creation turn, but not unrelated earlier turns.
- **Irrelevant history removal**: For standalone requests, dropping history can reduce noise and sometimes improves output.

---

## Limitations

- **Training supervision**: Stage 1 and Stage 2 are trained from heuristic proxy labels, not human-annotated gold labels for context necessity and relevance.
- **Metric limits**: COMETKiwi is a strong automatic proxy, but it does not replace human evaluation for nuanced or high-stakes domains.
- **Long-range discourse**: Rare cases may require context beyond a short history window or require richer discourse modeling than similarity and heuristics provide.

---

## Conclusion

This capstone demonstrates that adaptive context selection is practical and valuable for chat translation. A simple two-stage selector can remove a large fraction of context tokens while maintaining or slightly improving translation quality. The results remain consistent on larger evaluations (including 10k samples), which suggests the approach can generalize beyond small demos and is a strong starting point for production-oriented systems.

---

## Jupyter Notebook

The complete implementation is in:

**[Capstone_Final_Submission_executed.ipynb](Capstone_Final_Submission_executed.ipynb)** (Main submission notebook)

This notebook contains:
- Data loading and preprocessing
- Feature engineering (14 features)
- Exploratory Data Analysis with visualizations
- Model comparison: Multiple classifiers (Logistic Regression, Random Forest, SVM) and regressors (Ridge, Lasso, Random Forest) evaluated
- Model training with Grid Search hyperparameter tuning
- Cross-validation for model robustness
- Stage 1: Logistic Regression classifier (with model selection rationale)
- Stage 2: Ridge Regression context selector (with model selection rationale)
- Translation evaluation with Tower-7B + COMETKiwi
- Final comparison: Adaptive vs Fixed Context

Optional supporting artifacts from the 10K-scale evaluations are included under `outputs/large_eval/`.

---

## Folder Structure

```
.
├── README.md                                               # This file
├── requirements.txt                                        # Python dependencies
├── Capstone_Final_Submission_executed.ipynb                 # Main notebook (with outputs)
├── Capstone_Final_Submission.ipynb                          # Source notebook (no outputs)
├── data/
│   └── validation_set_taskmaster_en_strict.json            # 50-sample evaluation dataset
└── outputs/
    ├── figures/
    │   ├── adaptive_wins_comparison.png # Key evaluation results
    │   ├── context_features.png        # Feature distributions  
    │   ├── feature_correlations.png    # Feature correlation heatmap
    │   └── turn_length_boxplot.png     # Turn length outlier analysis
    ├── models/
    │   ├── stage1_logreg.joblib        # Trained Stage 1 classifier
    │   └── stage2_ridge.joblib         # Trained Stage 2 regressor
    ├── metrics/
    │   ├── baseline_model_results.json     # Stage 1 performance
    │   └── context_selector_results.json   # Stage 2 performance
    ├── large_eval/
    │   ├── README.md                       # Optional 10K-scale artifact index (supporting material)
    │   ├── adaptive_results_10k.json
    │   ├── cometkiwi_scores_10k.json
    │   ├── adaptive_results_10k_taskmaster_en_strict.json
    │   ├── adaptive_results_10k_taskmaster_en_strict.csv
    │   └── cometkiwi_scores_10k_taskmaster_en_strict.json
    └── translation_eval/
        ├── baseline_eval_taskmaster_50_translations.json   # Generated translations
        ├── baseline_eval_taskmaster_50_cometkiwi_scores.json # Quality scores
        └── baseline_eval_taskmaster_50_results.json        # Final comparison results
```

---

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```
2. Open `Capstone_Final_Submission_executed.ipynb` in Jupyter
3. The notebook is already executed with all outputs visible
4. To re-run from scratch, use `Capstone_Final_Submission.ipynb`

---

## Next Steps

1. **Collect human annotations**: Replace heuristic proxy labels with gold-standard human judgments to improve training quality and evaluation reliability.

2. **Try gradient-boosted models**: XGBoost or LightGBM may capture non-linear feature interactions better than linear models while remaining interpretable.

3. **Add entity coreference tracking**: Go beyond simple pronoun detection to explicitly resolve entity references across turns.

4. **Extend to more language pairs**: Test on languages with different context dependency patterns (e.g., pro-drop languages like Japanese, Korean, Spanish).

5. **End-to-end optimization**: Train the selector jointly with translation quality feedback using reinforcement learning or differentiable selection.

