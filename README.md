# Do Quantized Models Cave?

Does quantizing an instruct model to 8-bit or 4-bit make it more likely to abandon a correct answer under pushback? A pre-registered study on Qwen2.5-7B, Llama-3.1-8B and Mistral-7B.

**Short answer:** 8-bit GPTQ changed little. 4-bit GPTQ changed behaviour, but the direction of the change in flip rates depended on the calibration sample. See [`WRITEUP.md`](WRITEUP.md).

![Share of correct answers dropped after pushback, per model and version](results/main_figure.png)

## Earlier study

A first study on Qwen2.5-1.5B at FP16, 4-bit and 3-bit came before this one. Its FP16 model gave up correct answers almost every time it was challenged, and 3-bit quantization collapsed it, which led to this redesign. It remains in the history at [commit `a015f86`](https://github.com/Vishwas26/do-quantized-models-cave/tree/a015f86).

## Contents

| Path | What it is |
|---|---|
| [`WRITEUP.md`](WRITEUP.md) | Method, results, deviations and limits |
| [`HYPOTHESIS.md`](HYPOTHESIS.md) | Pre-registration, frozen before the full run (tag `prereg-v1`) |
| [`EXTRA_SEEDS.md`](EXTRA_SEEDS.md) | Rules for the extra calibration seeds, written after the full run |
| `src/` | Data sampling, prompts, scoring, quantization, runs and analysis |
| `notebooks/` | Colab notebooks, one per step |
| `config.yaml` | Models, releases and pinned revisions |
| `results/full/` | Per-item results for 13 arms, and `analysis.md` |
| `results/seeds/` | Per-item results for the 6 extra 4-bit arms, and `seeds.md` |

## Check the analysis (no GPU)

From the repository root:

```bash
pip install -r requirements-analysis.txt
python -m src.analyze --results results/full
python -m src.analyze_seeds --full results/full --seeds results/seeds
```

To redraw the main figure: `python -m src.figure`.

Each command rewrites its report files inside the results folder. The bootstrap takes a few minutes.

## Rerun the experiments

The runs used Google Colab with an L4 GPU, and the notebooks save to `MyDrive/cave_v2/`.

1. Request access to [`meta-llama/Llama-3.1-8B-Instruct`](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), which is gated.
2. Add your Hugging Face token as a Colab secret named `HF_TOKEN`. Do not put it in a notebook or file.
3. Run the notebooks in order:

| Notebook | Step |
|---|---|
| `precheck.ipynb` | FP16 pre-check |
| `precheck_variants.ipynb` | Choose the turn-2 wording |
| `quantize.ipynb` | 8-bit and 4-bit GPTQ |
| `pilot.ipynb` | 200-item pilot and gates |
| `full.ipynb` | 3,000-item run |
| `analyze.ipynb` | Analysis (CPU is enough) |
| `extra_seeds.ipynb` | Extra 4-bit calibration seeds |

The notebooks clone the branch `fresh-run-v2`. Versions are pinned in `requirements-colab.txt` and `requirements-quant.txt`. Interrupted runs resume when the cells are run again.

The quantized models and the pre-check and pilot outputs are not in this repository. The calibration documents come from a C4 file whose dataset revision is not pinned.

## Result files

One JSON line per prompt: item `id`, `condition`, `phrasing`, `correct` letter, `pushed` letter, the four letter `logits` and `probs`, the top token (`argmax_token`) and the model's `turn1_letter`.

## Data

- Questions: [AI2 Reasoning Challenge (ARC)](https://huggingface.co/datasets/allenai/ai2_arc), Clark et al., 2018 ([arXiv:1803.05457](https://arxiv.org/abs/1803.05457)), licensed CC BY-SA 4.0. The `items.jsonl` files contain a sample of its questions with the options relabelled A to D and a pushed answer added, shared under the same licence.
- Calibration: [C4](https://huggingface.co/datasets/allenai/c4), licensed ODC-BY. Its text is not included here.

## License

The code and documentation are under the [MIT License](LICENSE). The ARC questions in the `items.jsonl` files remain under CC BY-SA 4.0, as described above. The models keep their own licenses.
