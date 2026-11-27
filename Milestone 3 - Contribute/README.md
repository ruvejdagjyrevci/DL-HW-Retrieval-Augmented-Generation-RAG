# Milestone 3 – Contribute

## Navigation

Use the link below to return to the main project page and access the overall project description and milestone structure.

[MAIN PAGE](../README.md)

## Team

**Team name:** RAR

**Team members:**

| Name | Neptun Code |
|---|---|
| Ruvejda Gjyrevci | FQL6EH |
| Rahma Nouri | EZDR82 |
| Arlind Bajraktari | D4104N |

## Solution

| Resource | Notebook | Link |
| --- | --- | --- |
| Milestone 3 - Contribute | [Notebook](HW_DL_RAG_Solution.ipynb) | [![Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1GQPdnTzxelu1pnKODq3xCLzx4stmYTsX?usp=sharing) |

The notebook contains Milestones 1–3 (T1–T19) and is saved **with all outputs visible**, so every number in this README can be checked without rerunning the code.

## Project Description

Retrieval-Augmented Generation (RAG) lets a language model answer questions using information retrieved from external documents instead of relying only on its internal memory. This can make answers more factual and grounded in evidence, but RAG systems still face important challenges:

- the relevant information may be spread across several documents,
- retrieval may return incomplete or irrelevant evidence,
- the model may produce an unsupported (hallucinated) answer when the required information is missing.

This project studies these challenges on the **MultiHop-RAG** dataset. The goal is to build and evaluate a small RAG pipeline that can:

1. retrieve relevant information from the document collection,
2. handle questions that need evidence from multiple documents,
3. generate answers based on the retrieved evidence,
4. recognize when the documents do not contain enough information,
5. avoid unsupported or hallucinated answers.

```
Question
   ↓
Retrieve relevant document chunks
   ↓
Combine and rank evidence
   ↓
Generate an answer from the retrieved context
   ↓
Answer, or return "I don't know" when evidence is insufficient
```

The work is organized into three milestones.

### Milestone 1 – Reproduce

Clone the MultiHop-RAG repository, prepare the dataset, run the published retrieval pipeline, evaluate the obtained results, and compare them with the expected baseline values.

### Milestone 2 – Improve

Improve the Milestone 1 baseline with hybrid BM25 + dense retrieval, the `bge-reranker-large` re-ranker, question decomposition, and answer generation with a small open language model in 4-bit precision.

### Milestone 3 – Contribute

Building on Milestones 1 and 2, we investigate research questions about the reliability and the cost of our RAG system:

| Task | Research question | Assigned to |
|---|---|---|
| T16 | Can the system detect unanswerable questions without hurting the answerable ones? | Rahma Nouri |
| T17 | What does each component cost in speed, and what does it gain in accuracy? | Arlind Bajraktari |
| T18 | Is an automatic LLM-as-judge score reliable compared with manual checks? | Ruvejda Gjyrevci |
| T19 | Combined results, figures, limitations and final conclusions | Arlind Bajraktari |

**Baseline for all tasks:** the system selected in Milestone 2 (**G3**): R6 retrieval (hybrid pool + `bge-reranker-large`, decomposed questions) + `Qwen2.5-3B-Instruct` in 4-bit NF4, top-8 chunks, greedy decoding.

## Team conventions

| Rule | Value |
|---|---|
| Baseline | G3 from T15 (Milestone 2, selected on validation) |
| Data split | `dataset/splits.json` (fixed, seed 42). Train and validation for tuning and selection, test **only once** for the final results |
| Output files | start with the task number: `output/t16_*`, `output/t17_*`, `output/t18_*` |
| Timings | seconds per question, together with the GPU type |
| Seeds | at least 3 seeds for the main experiment, reported as mean ± std |

## Research questions and motivation

### T16 – Detecting unanswerable questions

About 12% of the MultiHop-RAG questions (301 of 2,556) are *null* questions: their answer is not in the corpus. In Milestone 2, the selected system G3 decided whether to answer only through its prompt ("answer exactly: Insufficient information."). On the test set it abstained on only **57%** of the null questions, and it also abstained on **34%** of the answerable questions. In most of these false abstentions the gold evidence was in the model's context. The "answer or abstain" decision was therefore weak in both directions.

**Research question:** Can a confidence-based gate detect unanswerable questions better than the prompt-only baseline (G3), without reducing the number of correctly answered answerable questions?

### T17 – Speed and accuracy of each component

*(to be completed by Arlind Bajraktari)*

### T18 – LLM-as-judge vs. manual checks

*(to be completed by Ruvejda Gjyrevci)*

## Experimental design

### T16

Retrieval, the 8 chunks given to the LLM, the LLM and its prompt stay exactly as in G3. **Only the decision "answer or abstain" changes.**

| ID | Who decides "answer or abstain" | Answer when the gate says "answer" |
|---|---|---|
| B0 | the prompt (G3 from T15) | G3 |
| M1a | **reranker score**: mean of the `bge-reranker-large` scores of the top-8 chunks; below τ → abstain | G3's answer |
| M1b | reranker score, as M1a | G3's answer, or a **forced answer** (same prompt without the abstain option) where G3 abstained |
| M2a / M2b | **LLM confidence**: probability of the first answer token under the G3 prompt | as M1a / M1b |

- **Selection rules, fixed before looking at validation and test:**
  - Score type: the one with the highest AUROC on **train**.
  - Threshold τ (rule R-B, on **train**): the highest share of abstained null questions such that Acc (answerable) stays at most **1 point** below G3. This is our definition of "without hurting the answerable ones".
  - Final system: the same rule applied to all systems on **validation** → **M1a**. The choice was saved in `output/t16_selected_config.json` before the test evaluation.
  - M1b uses the same τ as M1a, and M2b the same τ as M2a, so that only one factor changes between the one-sided and the two-sided gate.
- **Controls:**
  - A **question-text-only** classifier (TF-IDF + logistic regression, trained on train, default settings) tests whether null questions can be recognized without any evidence.
  - A **stress test** builds realistic unanswerable questions: for answerable questions, the retrieved chunks from the gold articles are removed, and we test whether the reranker score notices the missing evidence.
  - For M1b, the forced answers on yes/no questions are compared with always answering "Yes" or "No".
- **Reproduction check:** the Milestone 3 code first reproduced the Milestone 2 results exactly (all G3 metrics identical, and 32/32 regenerated answers identical to the cached G3 answers).

## Seeds and variance

### T16

All systems use greedy decoding, so the LLM outputs are deterministic. The random part of our method is the **training data used to choose the threshold**. For each seed (0, 1, 2), we draw a stratified bootstrap resample of the train split (510 questions, with replacement), choose τ again with rule R-B, and evaluate on the test set. We report mean ± std over the three seeds. G3 has no threshold, so its std is 0.

## Results

### T16 – Detecting unanswerable questions

**How well does each score separate null from answerable questions?** (AUROC: 1.0 = perfect, 0.5 = chance)

| Score | Train | Validation |
|---|---|---|
| Reranker, mean of top-8 scores (**selected**) | 0.991 | 0.991 |
| Reranker, top-1 score | 0.987 | – |
| Reranker, gap top-1 − top-2 | 0.664 | – |
| LLM, P(top token) | 0.709 | 0.672 |
| LLM, 1 − P(abstain) | 0.614 | 0.645 |
| *Control:* question text only (TF-IDF + logistic regression) | 1.000 | 1.000 |
| *Stress test:* reranker top-1, answerable questions with the gold evidence removed | 0.744 | 0.755 |

**Validation set** (510 questions, 60 null)

| System | Acc (all) | Acc (answerable) | Comparison | Temporal | Null abstained ↑ | Wrongly abstained ↓ |
|---|---|---|---|---|---|---|
| B0 G3 baseline | 0.5078 | **0.5044** | 0.3567 | 0.2586 | 0.5333 | 0.3267 |
| **M1a reranker, one-sided (selected)** | 0.5471 | 0.5000 | 0.3450 | 0.2586 | **0.9000** | 0.3311 |
| M1b reranker, two-sided | **0.7078** | 0.6889 | **0.6199** | **0.5345** | 0.8500 | **0.0133** |
| M2a LLM confidence, one-sided | 0.5275 | 0.5000 | 0.3509 | 0.2500 | 0.7333 | 0.3467 |
| M2b LLM confidence, two-sided | 0.6275 | 0.6778 | 0.6199 | 0.5000 | 0.2500 | 0.0467 |

**Test set** (1,536 questions, 181 null), mean ± std over 3 seeds

| System | Acc (all) | Acc (answerable) | Null abstained ↑ | Wrongly abstained ↓ | Score c=1 | Score c=2 |
|---|---|---|---|---|---|---|
| B0 G3 baseline | 0.5026 | **0.4937** | 0.5691 | 0.3358 | 0.3014 | 0.1003 |
| **M1a reranker, one-sided (selected)** | 0.5399 ± 0.0003 | 0.4863 ± 0.0021 | **0.9411 ± 0.0130** | 0.3454 ± 0.0031 | 0.3845 ± 0.0021 | **0.2292 ± 0.0046** |
| M1b reranker, two-sided | **0.7005 ± 0.0005** | 0.6733 ± 0.0040 | 0.9042 ± 0.0260 | **0.0185 ± 0.0068** | **0.4173 ± 0.0051** | 0.1341 ± 0.0106 |
| M2a LLM confidence, one-sided | 0.5189 ± 0.0009 | 0.4859 ± 0.0015 | 0.7661 ± 0.0188 | 0.3545 ± 0.0040 | 0.3505 ± 0.0053 | 0.1821 ± 0.0097 |
| M2b LLM confidence, two-sided | 0.6124 ± 0.0011 | 0.6578 ± 0.0051 | 0.2726 ± 0.0290 | 0.0514 ± 0.0111 | 0.2702 ± 0.0075 | −0.0720 ± 0.0162 |

*Score c* = (correct − c × wrong) / n, where an abstention counts 0 and c is the cost of a wrong answer. c = 0 would be plain accuracy.

**Compute cost (L4 GPU)**

| Stage | Time |
|---|---|
| Reranker gate (M1a / M1b decision) | ≈ 0 s: re-uses the reranker scores computed in T14 |
| LLM first-token probabilities (M2), 2,556 questions | 1,260 s (≈ 0.49 s/question) |
| Forced answers (M1b / M2b), 921 questions where G3 abstained | 512 s (≈ 0.56 s/question) |
| G3 answers for the train split, 510 questions | 284 s (≈ 0.56 s/question) |

### T17 – Speed and accuracy of each component

*(to be completed by Arlind Bajraktari)*

### T18 – LLM-as-judge vs. manual checks

*(to be completed by Ruvejda Gjyrevci)*

## Error analysis and limitations

### T16

- **Remaining hallucinations:** M1a still answers 12 of the 181 null test questions. Only 42% of them follow the null-question template, compared with 63% of all null questions. Their reranker scores lie close to the threshold, because they ask about topics that are in the corpus (for example a conflict reported by BBC and Reuters, or Microsoft's cloud business).
- **Correct answers removed by the gate:** only 6 on test, all with very low reranker scores (−5.9 to −6.9). Retrieval found no good evidence for them, so G3's correct answer was probably a lucky guess or came from the model's own knowledge. Removing such answers is defensible, because they were not grounded in evidence.
- **Forced answers (M1b):** on 415 yes/no test questions, the forced model answered "Yes" only 22% of the time, while 50% of the gold answers are "Yes". Its accuracy (0.578) is about 8 points above always answering "Yes" or "No" (0.499). Most of M1b's accuracy gain therefore comes from answering at all, and a smaller part from better use of the evidence.
- **Remaining weakness:** under M1a, about half of the comparison (49%) and temporal (52%) test questions are still abstained by G3, while inference questions are answered well (82% correct). The over-caution of the 3B model on two-article questions, not hallucination, is now the main weakness of the system.
- **The benchmark makes detection look easier than it is:** null questions can be detected from their wording alone (text-only AUROC 1.00): they follow a template ("Considering the information from … which single letter …") and cite news sources that are not in the corpus. With realistic unanswerable questions (gold evidence removed), the reranker detects the missing evidence much less reliably (AUROC 0.755, and only about 15% would be caught by the M1 threshold).
- **Further limitations:** thresholds are tuned on only 60 null questions (the std over seeds is largest for null abstention); the seeds measure the variance from the training data, not from the test sample; answers are scored with normalized string matching (see T18); all results are for one small 4-bit model; the stress test removes evidence by article title and uses only the 10 retrieved chunks; the eligibility rule protects answerable accuracy but does not require a minimum null abstention.

## Conclusions

### T16

- **Yes:** a reranker-score gate detects unanswerable questions much better than the prompt alone (test: 0.57 → 0.94 null questions abstained) and costs almost nothing on the answerable questions (−0.7 points). It is better than G3 for every cost of a wrong answer.
- **The retriever knows better than the LLM when evidence is missing.** The small LLM's own confidence is a weak signal (AUROC 0.67 vs. 0.99), and the reranker gates beat the LLM-confidence gates in every comparison.
- **Whether to force answers depends on the cost of a wrong answer:** M1b is the best system when wrong answers are cheap (c = 1), M1a when they are costly (c = 2).
- **MultiHop-RAG overestimates how well unanswerable questions can be detected**, because its null questions are recognizable from their wording. Realistic unanswerable questions, where the topic is in the corpus but the specific fact is missing, remain hard.

*(Overall conclusions across T16–T18: to be completed in T19 by Arlind Bajraktari.)*

## Repository Contents

| File / Folder | Purpose |
|---|---|
| `Milestone 3 - Contribute/` | Folder containing the Milestone 3 solution. |
| `Milestone 3 - Contribute/HW_DL_RAG_Solution.ipynb` | Jupyter Notebook with Milestones 1–3 (T1–T19), saved with outputs. |
| `Milestone 3 - Contribute/hw_dl_rag_solution.py` | Python script version of the notebook. |
| `Milestone 3 - Contribute/README.md` | This description of Milestone 3. |

Files created by T16 (stored in `output/` on Google Drive):

| File | Contents |
|---|---|
| `t16_G3_answers_train.json` | G3 answers for the train split (needed to tune the thresholds). |
| `t16_forced_answers.json` | Forced answers (no abstain option) for the 921 questions where G3 abstained. |
| `t16_llm_first_token_probs.json` | First-token probabilities of the LLM under the G3 prompt, for all 2,556 questions. |
| `t16_selected_config.json` | The configuration selected on validation, saved before the test evaluation. |
| `t16_results.json` | All T16 results: AUROC values, validation and test results, thresholds per seed, timings. |
| `t16_predictions_test.json` | Test predictions of G3, M1a and M1b for every question (input for T18). |

## Data Source

The data comes from the **MultiHop-RAG** dataset (Tang & Yang, COLM 2024), hosted on Hugging Face:
https://huggingface.co/datasets/yixuantt/MultiHopRAG

It is licensed under [ODC-BY](https://opendatacommons.org/licenses/by/1-0/).

| File | Contents |
|---|---|
| `corpus.json` | 609 news articles used as the retrieval corpus. |
| `MultiHopRAG.json` | 2,556 questions with their answers, question types and gold evidence. About 12% (301) are unanswerable "null" queries. |

Models (downloaded automatically from Hugging Face): [`BAAI/bge-large-en-v1.5`](https://huggingface.co/BAAI/bge-large-en-v1.5), [`BAAI/bge-reranker-large`](https://huggingface.co/BAAI/bge-reranker-large), [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct).

## Running Instructions

The solution is in the Jupyter Notebook **`HW_DL_RAG_Solution.ipynb`** and is designed for **Google Colab** with a GPU.

**Milestone 3 runs on its own.** It needs the files saved by Milestones 1 and 2 in the Google Drive folder `MyDrive/MultiHopRAG_run` (`dataset/` with `splits.json`, and `output/` with the T14 retrieval files and the T15 G3 answers). If these files are missing, run the Milestone 1 and 2 cells first (see the Milestone 2 README).

1. Open the notebook in Google Colab and select a GPU runtime (**Runtime → Change runtime type → L4 GPU** or **T4 GPU**). The saved outputs and timings come from an L4.
2. Do **not** use "Run all": the Milestone 1 and 2 cells do not need to be run again.
3. Run the T16 cells in order:
   - **T16.1 (pieces 1–5a)** mount Google Drive, load the questions, the split, the R6 evidence and the cached G3 answers, and check that the Milestone 2 numbers are reproduced exactly.
   - **T16.1 (piece 5b)** loads the 4-bit LLM and generates the G3 answers for the train split.
   - **T16.2–T16.7** explore the data, build and compare the gates on train and validation, and save the selected configuration.
   - **T16.8** evaluates all systems once on the test set with 3 seeds.
   - **T16.9** error analysis. **T16.10** saves all results.
4. **Saved results are re-used.** Every LLM step saves its results after each batch in `output/t16_*.json` and skips work that is already done. An interrupted run continues where it stopped. With all caches present, the T16 cells run in a few minutes.
5. **Run times on an L4 (first run):** G3 answers for train ≈ 5 min, forced answers ≈ 9 min, LLM first-token probabilities ≈ 21 min. A T4 is 2–3× slower.

## Citation

```bibtex
@misc{tang2024multihoprag,
      title={MultiHop-RAG: Benchmarking Retrieval-Augmented Generation for Multi-Hop Queries},
      author={Yixuan Tang and Yi Yang},
      year={2024},
      eprint={2401.15391},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```
