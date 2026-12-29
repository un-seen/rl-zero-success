# rl-zero-success

Can reinforcement learning (RL) teach a model something it never gets right? This is the code behind [the hedwigai post](https://www.hedwigai.com/blog/can-rl-teach-new-skills). The model weights and the result of every run are [on Hugging Face](https://huggingface.co/datasets/hedwigai/rl-zero-success).

The task is to reverse six digits, then add 3 to each. Each prompt has one right answer, so a model's true chance of success can be calculated instead of estimated. Pass/fail RL rewards only a fully correct answer.

| Models before RL | Count | Improved | Reached 50% | Reached 85% |
|---|---|---|---|---|
| No success in 128,000 attempts | 7 | 0 | 0 | 0 |
| At least one success | 33 | 27 | 16 | 13 |

Scores are the average chance that one attempt is right, over 500 prompts kept out of training. "Improved" means up by at least one percentage point.

## Set up

The code uses [MLX](https://github.com/ml-explore/mlx) and has been run only on a Mac with Apple silicon.

```sh
git clone https://github.com/un-seen/rl-zero-success && cd rl-zero-success
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt huggingface_hub
hf download hedwigai/rl-zero-success --repo-type dataset --local-dir . \
  --include "weights/*" "runs/*" "runs2/*"
```

## Check the figures

These read the saved runs and print the numbers in the post.

```sh
python analyze.py          # the main experiment and the paired check
python analyze.py first    # the first experiment
python facts.py            # prompts failed 128 times, before and after RL
python plateau.py          # the models stuck at 10.6%
python softmax_check.py    # the arithmetic
```

## Repeat a run

```sh
python reproduce.py 8 14   # base model 8, 14 worked-example updates
```

It takes a minute or two on a recent Mac and prints our score beside yours. We repeated two runs this way, and both matched to at least four decimal places.

**Start from the published weights.** Training on a GPU varies slightly from run to run, and the differences grow. When we retrained a base model from the same seed, its score before RL came out different.

To repeat a whole experiment, move `runs2` aside and run `python run2.py 0` and `python run2.py 1`. Both scripts skip any run already saved. `run.py` is the first experiment, and it ends with long reruns that we stopped after one.

## Files

| File | What it is |
|---|---|
| `PLAN.md` | Predictions and definitions, written before the first run, and what changed afterwards |
| `lab.py` | The model, the task and the training |
| `run2.py` | The main experiment: learning rate 1e-5, base models 6 to 10 |
| `run.py` | The first experiment: learning rate 1e-4, base models 1 to 5 |
| `diag.py` | Why the first experiment made many models worse |
| `results1.json`, `results2.json` | Summaries that `analyze.py` writes |
| `pilot.py`, `pilot2.py`, `chk.py` | The pilot on base model 900, left out of every result, and a check of the test prompts |

The task, training and analysis are as we ran them. For release, we changed how the weights load and save (safetensors, which is safe to open, instead of pickles). We also removed a pause for our busy computer and added `reproduce.py`.

## Limits

These are very small models on one artificial task, so the percentages will not carry over to a large language model. The 40 models come from five base models and are not fully independent. Each setting was run once per model.

Code: MIT. Weights and results: CC BY 4.0.
