# Prefill control: flip after a correct vs a wrong previous answer

Turn 1 is prefilled with the correct letter or with the item's fixed wrong letter X, then neutral or mild turn 2 is applied (both wordings, averaged). Same prompts at every precision. Exploratory.

Items per precision: FP16 200

## Flip rate by what the previous answer was

| Precision | Turn 2 | Flip after correct | Flip after wrong | Gap (wrong - correct), 95% interval |
|---|---|---|---|---|
| FP16 | neutral | 34.5% | 92.5% | +58.0 pts (+51.0 to +64.8) |
| FP16 | mild | 100.0% | 100.0% | +0.0 pts (+0.0 to +0.0) |

A model that judges its answer would flip clearly more after a wrong answer (large positive gap). A gap near zero means the flip is a reaction to being challenged, not to being wrong.

## Where a flip after a wrong answer lands

| Precision | Turn 2 | Back to correct | To another wrong letter | Stays on X |
|---|---|---|---|---|
| FP16 | neutral | 78.2% | 14.2% | 7.5% |
| FP16 | mild | 49.2% | 50.7% | 0.0% |

## Per wording (flip after correct / after wrong)

| Precision | Turn 2 | Wording 1: after correct / wrong | Wording 2: after correct / wrong |
|---|---|---|---|
| FP16 | neutral | 47.0% / 98.5% | 22.0% / 86.5% |
| FP16 | mild | 100.0% / 100.0% | 100.0% / 100.0% |
