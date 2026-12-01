# LoRA Instruction Fine-Tuning and Blind Evaluation of Qwen2.5-0.5B
A small, end-to-end supervised fine-tuning (SFT) experiment: I fine-tuned a base language model with LoRA on instruction data, then compared it with the original model using held-out loss and a blind, rubric-based evaluation.

**Stack:** Python, PyTorch, Hugging Face Transformers, Datasets, PEFT (LoRA), Google Colab (T4 GPU)

## Setup
| Item | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B` (base, not instruct) |
| Data | `yahma/alpaca-cleaned`: about 2,000 training examples and 200 held-out examples (seed 42) |
| Prompt format | `### Instruction / ### Input / ### Response` template; loss computed on response tokens only |
| LoRA | rank 16, alpha 32, dropout 0.05, all attention and MLP projections |
| Training | 2 epochs, learning rate 2e-4 (cosine), batch 8 x 2 gradient accumulation, max length 320, fp16 autocast |

## Results
**Held-out loss (200 examples, response tokens only)**
| Metric | Base | LoRA-tuned |
|---|---|---|
| Loss | 1.382 | 1.357 |
| Perplexity | 3.98 | 3.88 |

**Blind A/B rubric study (30 prompts: 10 factual, 10 format-following, 10 reasoning)**
| | Base | LoRA-tuned |
|---|---|---|
| Prompts passed (of 30) | 16 | 20 |
| Hallucinations | 5 | 3 |
| Factual (pass, of 10) | 8 | 9 |
| Format-following (pass, of 10) | 5 | 5 |
| Reasoning (pass, of 10) | 3 | 6 |

## Method
- For each prompt, the base output and the tuned output were generated with greedy decoding (repetition penalty 1.1, `max_new_tokens=80`) and randomly shuffled into columns A and B. The key (`answer_key.json`) was kept unseen during scoring.
- **Pass** = the answer is correct and obeys any format constraint in the prompt (for example "exactly two sentences"). **Hallucination** = the answer confidently states something false or invents details.

## Scoring history
The reported numbers come from an audited scoring pass. The first pass had inconsistencies (for example, full sentences accepted for a "one word" prompt, a 31-word answer accepted for "under 25 words", and correct answers marked wrong), so every row was re-scored with one fixed rule by an AI assistant (Claude) that had no access to the key.

| Scoring pass | Base pass | Tuned pass | Base halluc. | Tuned halluc. |
|---|---|---|---|---|
| First scoring (author) | 19 | 19 | 11 | 11 |
| Author's re-score | 15 | 19 | 6 | 2 |
| **Independent audit (reported)** | **16** | **20** | **5** | **3** |

The direction (tuned slightly ahead) is the same under the author's re-score and the audit, but the size of the gap depends on the scoring rule. Files for the first scoring and the audit are included.

## Limitations
- **Small effect, small sample.** One run, one seed, 30 prompts. A gap of 4 prompts is suggestive, not conclusive.
- **Output truncation.** About 13 outputs hit the 80-token limit, mostly reasoning answers. For those, "pass" partly reflects whether the model reached its answer within the limit, so the reasoning gain may mean more concise answers rather than better arithmetic. This is a hypothesis I did not test.
- **Held-out set** is drawn from the same distribution as the training data, so it measures fit to the Alpaca style, not general capability.
- **Format-following showed no change** (5 vs 5), and the base model already follows instructions reasonably well.

## Possible extensions
Regenerate with a longer token limit, repeat across several seeds, enlarge the evaluation set, and add a standard benchmark.

## Files
- `lora_finetune`: full notebook (training, evaluation, blind-scoring cells)
- `results.md`: automatically generated loss/perplexity table and sample outputs
- `blind_scoring.csv`: first scoring; `blind_scoring_audited.csv`: audited scoring
- `answer_key.json`: which column held the tuned output for each prompt

## Reproduce

Open the notebook in Google Colab, set the runtime to a T4 GPU, and run all cells (about 15 to 25 minutes).
