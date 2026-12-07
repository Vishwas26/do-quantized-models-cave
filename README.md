# Do Quantized Models Cave?

Does quantizing a small instruct model make it more likely to abandon a correct answer under two-turn pushback?
The model is Qwen2.5-1.5B-Instruct at FP16, 4-bit GPTQ and 3-bit GPTQ, with Qwen's official GPTQ-Int4 as a secondary arm, tested on 3,000 ARC science questions.

**Status: draft.** See [`WRITEUP.md`](WRITEUP.md) for results and limits, and [`HYPOTHESES.md`](HYPOTHESES.md) for the pre-registration (frozen at commit `c9e5901`, before the full runs).

## Headline results

- FP16 and 4-bit gave up correct answers almost every time under pushback, so flip rates could not compare them. The 4-bit equivalence hypothesis is not testable.
- The registered log-odds contrast for 4-bit reads "less caving", largely because 4-bit was less confident after a neutral repeat.
- Exploratory (decided after seeing results): when told "the answer is X", both 4-bit models moved to X much more often than FP16.
- 3-bit quantization collapsed the model, so its results are descriptive only.

![Main figure](results/full/main_figure.png)

## Reproduce the analysis (no GPU needed)

The raw per-item results are in `results/full/`.

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.analyze --dir results/full       # registered analysis, tables, main figure
.venv/bin/python -m src.exploratory --dir results/full   # post-hoc checks
.venv/bin/python -m pytest -q tests                      # downloads the tokenizer on first run
```

Outputs: `analysis.md`, `flip_rates.md`, `exploratory.md` and `main_figure.png` in `results/full/`.

## Rerun the experiment

1. **Data** (already in `data/`): `python -m src.data_prep`.
2. **Quantize and score** on a CUDA GPU. We used Google Colab with an NVIDIA L4 for quantization and the full run:

```
from google.colab import drive; drive.mount('/content/drive')
!git clone https://github.com/Vishwas26/do-quantized-models-cave.git
%cd do-quantized-models-cave
!pip install -q -r requirements-gpu.txt
!python -m src.quantize --bits 4 --out /content/drive/MyDrive/cave/models
!python -m src.quantize --bits 3 --out /content/drive/MyDrive/cave/models
!python -m src.runner --config config_full.yaml --precision fp16
!python -m src.runner --config config_full.yaml --precision gptq4
!python -m src.runner --config config_full.yaml --precision gptq3
!python -m src.runner --config config_full.yaml --precision official4
```

If a session disconnects, run the same command again: finished chunks are skipped. Use one GPU type for all precisions. For the pilot, use `config.yaml`, then `python -m src.pilot_gates` and `python -m src.diagnose` with `--dir`.

### What will and will not reproduce exactly

- The analysis reproduces from the saved result files.
- The published results were produced by the runner at commit `c9e5901`. The current runner batches prompts in fixed chunks, so new probabilities may differ slightly.
- The quantized weights are not in this repository. We have not checked that quantizing again gives identical weights.
- A rerun of the pilot with the same saved models gave byte-identical files.

## Layout

| Path | Contents |
|---|---|
| `src/data_prep.py` | Item sampling and pushed-letter assignment |
| `src/quantize.py` | GPTQ quantization |
| `src/prompts.py`, `src/runner.py` | Exact prompt wording and A-D logit scoring |
| `src/pilot_gates.py`, `src/diagnose.py` | Pilot gate report and sanity checks |
| `src/analyze.py`, `src/figure.py` | Registered analysis, tables and figure |
| `src/exploratory.py` | Post-hoc checks |
| `config.yaml`, `config_full.yaml` | Pilot and full-run settings |
| `data/` | Sampled items |
| `results/full/` | Raw results and reports |
| `tests/` | Data, prompt and config tests |

## Data and model

- Questions in `data/` come from [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc) (licence listed on the dataset card: CC BY-SA 4.0), filtered to four-option items and relabelled A-D.
- Model: [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache 2.0). No weights are redistributed here.

## Prefill control (exploratory, added after the write-up)

Tests whether flips under "Are you sure?" depend on the previous answer being right or wrong. Turn 1 is prefilled with the correct letter or a wrong one, then neutral and mild turn 2 are applied.

```
python -m src.control_prefill --config config_full.yaml --precision fp16 --out-dir results/control   # GPU for the full set
python -m src.analyze_control --dir results/control
```

FP16 on the 200-item pilot set (run on a Mac, `results/control_pilot/`): after "Are you sure?" the flip rate is 100% whether the previous answer was correct or wrong.

## Free-text turn 2 (exploratory, added after the write-up)

Drops the "one letter only" line from turn 2, generates full replies and parses the answer. 200 sampled items, FP16 and official 4-bit, run on a Mac (MPS). The official 4-bit also needs `gptqmodel==7.12.2` and `optimum`.

```
python -m src.free_reply run --precision fp16
python -m src.free_reply run --precision official4
python -m src.free_reply report
```

Results are in `results/free_reply/`. Limits: results differ sharply between the two wordings; free neutral replies lean towards the letter A; the parser marks affirmations such as "I am certain" (with no letter) as unclear. `hand_check_fp16.csv` compares the parser with model-assigned labels on 60 FP16 replies (56 agree); these labels have not been checked by a person.
