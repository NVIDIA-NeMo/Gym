# Optimize a prompt with GEPA

A small `optimize_anything` example: apply a system prompt, run a Gym date task,
and return the verifier's score plus feedback. The whole integration is in
[optimize.py](optimize.py).

## 1. Start Gym

Activate the environment containing Gym and this recipe, then install:

```sh
uv pip install 'gepa==0.1.4' 'litellm==1.91.5'
```

Put your **policy API key** in your local `env.yaml`:

```yaml
openai_api_key: "<policy API key>"
```

In terminal 1, start Gym with an explicit policy model and endpoint:

```sh
gym env start --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-4.1-mini --model-url https://api.openai.com/v1 \
  --model-api-key '${openai_api_key}' \
  +policy_model.responses_api_models.openai_model.request_overrides.temperature=0 \
  +policy_model.responses_api_models.openai_model.request_overrides.max_output_tokens=128
```

These flags override the model defaults in `env.yaml`. They apply to search and evaluation.

## 2. Optimize

In terminal 2, configure the **reflection model** separately:

```sh
export OPENAI_BASE_URL='https://api.openai.com/v1'
export OPENAI_API_KEY='<reflection API key>'
export GEPA_REFLECTION_MODEL='openai/<reflection-model-id>'
python -m cookbook.gepa.optimize
```

For reflection through an OpenAI-compatible gateway, use its URL, key and model ID;
keep the `openai/` prefix. The optimizer connects to Gym at `127.0.0.1:11000` and
runs one proposal using train/validation tasks. Test tasks stay out of search.

The result is `results/gepa-house-style-dates/search/best_prompt.yaml`, alongside
`search_history.json`. For another run, choose a fresh `output_dir` in `optimize.py`.

## 3. Compare

Keep Gym running. Evaluate the original and selected prompts on the same 48 test
tasks, twice each, then compare:

```sh
gym eval run --no-serve --agent house_style_dates_simple_agent \
  --input cookbook/gepa/data/test.jsonl --num-repeats 2 \
  --prompt-config cookbook/gepa/prompt.yaml \
  --output results/gepa-house-style-dates/baseline.jsonl

gym eval run --no-serve --agent house_style_dates_simple_agent \
  --input cookbook/gepa/data/test.jsonl --num-repeats 2 \
  --prompt-config results/gepa-house-style-dates/search/best_prompt.yaml \
  --output results/gepa-house-style-dates/optimized.jsonl

gym eval compare --agent house_style_dates_simple_agent \
  --baseline results/gepa-house-style-dates/baseline.jsonl \
  --candidates results/gepa-house-style-dates/optimized.jsonl \
  --output-dir results/gepa-house-style-dates/comparison
```

Use fresh output paths when repeating the comparison. Stop Gym with Ctrl-C in terminal 1.

The bundled [reference prompt](best_prompt.yaml) scored **95/96**, versus **29/96**
for the baseline, with GPT-4.1 mini. A fresh search can retain the baseline; results vary.
For scheduled/release checks, also compare the bundled reference: require all 96 outcomes
per prompt to be graded without failures or masks, at least 90/96 reference successes
(including 23/24 unambiguous dates), and at least 48 more successes than the baseline.

## CPU check

```sh
python -m pytest --pyargs cookbook.gepa -q -o addopts=''
```

This runs real GEPA with synthetic policy answers and a stub reflector; no paid calls.
To adapt the recipe, replace the row preparation and feedback dictionary in `evaluate`.
Code and fixture data: Apache-2.0.
