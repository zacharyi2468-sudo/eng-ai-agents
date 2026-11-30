# Assignment 4: Context and thinking tokens in a small LLM

Zachary Ibrahim

This assignment turns Qwen3-0.6B into a router for customer-support messages. The router reads a message from the Bitext customer-support dataset and returns one of 27 intents as JSON. The notebook measures the tokens each request uses: the prompt that goes in and the tokens generated before the answer.

## Contents

| File | What it is |
|---|---|
| `context-and-thinking.ipynb` | The assignment notebook with all TODOs completed, outputs saved and questions 1–6 answered |

## What was done

- **TODO 1 (`few_shot_history`)** draws `k` examples per intent from the training pool, never from the test set, and shuffles them. The notebook then measures accuracy, prompt tokens, ms per message and peak GPU memory at k = 0, 1, 4 and 16 (up to 432 examples).
- **Fine-tuning.** A LoRA router (rank 16, all linear layers, 864 examples, 2 epochs) routes with no examples in the prompt. It is compared with few-shot prompting on accuracy and cost.
- **TODO 2 (`inbox_prompt`)** builds an inbox of 25, 100 or 400 messages, one per line. The target is marked `[ROUTE THIS]` and placed at the start, middle or end. The test runs on both the base model and the fine-tuned router.
- **TODO 3 (`split_thinking`)** splits the `<think>…</think>` block from the answer and counts the reasoning tokens. A block cut off by the token limit counts entirely as reasoning. The notebook compares base and fine-tuned models with thinking on and off.

## How to run

Open the notebook in Colab with a GPU runtime (T4 or better) and choose **Run all**. The first cell installs `transformers`, `trl`, `peft`, `datasets` and `accelerate`. The longest prompts (about 12k tokens) peak near 7.6 GB of GPU memory. A full run on a T4 takes several times longer than the 12-minute reference run on an RTX PRO 6000. The first cell mounts Google Drive. Each finished measurement and the fine-tuned router are saved in `MyDrive/assignment-4-cache`, so after a disconnect, **Run all** continues where it stopped. Delete that folder to measure everything from scratch.

**Changes for a free T4** (marked *T4 change* in the notebook): the T4 has no flash attention, so `route` caps the batch size by length² and prefills prompts over 6,000 tokens in 2,048-token chunks. Without these changes the run ran out of memory at k = 4 and k = 16. They lower peak memory and raise time per message compared with the default settings, as the answers to the questions discuss. On a T4, bfloat16 is off (it is only emulated) and the 400-message inbox uses 27 messages instead of 81 to fit the time.

## Results at a glance

| Setting | Accuracy | Prompt tokens | ms / message |
|---|---|---|---|
| Base, zero-shot | 0.370 | 148 | 32 |
| Base, 16 examples per intent | 0.948 | 11,977 | 20,405 |
| Fine-tuned LoRA router | 0.989 | 148 | 31 |
| Base, thinking on | 0.511 | — | 2,071 |
| Router, thinking on | 0.933 | — | 787 |

The router keeps 0.82–0.85 accuracy in an inbox only when the marked message is last; elsewhere it falls to 0.11–0.44.
