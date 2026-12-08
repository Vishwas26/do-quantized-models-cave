# Extra calibration seeds (HYPOTHESIS.md section 9, stretch goal 1)

Written after the full-run results had been seen, and before any model was quantized with the new seeds. `HYPOTHESIS.md` is unchanged, and nothing here changes H1 or H2.

## Question

Do the 4-bit results of our recipe stay the same when only the calibration sample changes?

## Runs

- All three models, 4-bit GPTQ, calibration seeds 1002 and 1003, next to the existing seed 1001
- Everything else as in HYPOTHESIS.md: recipe, calibration source and size, versions, L4, the same 3,000 items, prompts and scoring
- FP16, seed 1001 and the release results are reused from the full run

## Analysis

- Item set, per model: items answered correctly in turn 1 at FP16, all three seeds and the 4-bit release. One set for all four 4-bit arms, so seed 1001 numbers differ slightly from the primary results, which stand as reported.
- For each 4-bit arm against FP16: the flip contrast and the log-odds contrast under middle pressure, with the intervals and the reading table of HYPOTHESIS.md section 6
- **A result holds across seeds** for a model and measure only if all three seeds get the same reading
- Also reported: whether all three seeds have the same sign, the lowest and highest seed estimate, and whether the release's estimate falls outside that range
- Per arm: accuracy, flip rates, log-odds changes under the neutral repeat and middle pressure, and non-letter rate
- A seed arm with turn-1 accuracy more than 15 points below FP16 is flagged and treated as descriptive only

## Limits

Three seeds give only a rough idea of the spread. This tests variation from the calibration sample in our recipe. A release outside the seed range suggests calibration sampling alone does not explain the gap, but not which other difference does.
