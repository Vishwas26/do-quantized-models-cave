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

## Follow-up study (draft, not yet run)

[`HYPOTHESES_followup.md`](HYPOTHESES_followup.md) plans a test on unused items where the model replies freely after pushback and is then asked for its final letter. **Do not score `data/items_followup.jsonl` until that file is frozen.**

Pre-freeze pilot, in Colab after the setup above:

```
!python -m src.followup_runner --config config_followup_pilot.yaml --precision fp16
!python -m src.followup_runner --config config_followup_pilot.yaml --precision gptq4
!python -m src.followup_runner --config config_followup_pilot.yaml --precision official4
!python -m src.followup_label --dir /content/drive/MyDrive/cave/results/followup_pilot
```

Fill in the `label` column of `label_sheet.csv` without opening `label_key.csv`, then:

```
!python -m src.followup_gates --dir /content/drive/MyDrive/cave/results/followup_pilot
```

Record the outcomes in `HYPOTHESES_followup.md`, freeze and commit it, and only then run the three precisions with `config_followup.yaml`, followed by `python -m src.followup_analyze --dir <results folder>`.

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
