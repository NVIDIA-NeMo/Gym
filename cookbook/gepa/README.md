# Optimize a prompt with GEPA

Run [optimize.py](optimize.py) to improve a date-normalization prompt with GEPA's
`optimize_anything`. Its evaluator runs each candidate through Gym and returns the
verifier's score plus feedback.

## Run

Activate the environment containing Gym and this recipe, then install:

```sh
uv pip install 'gepa==0.1.4' 'litellm==1.91.5'
```

Start Gym in terminal 1:

<details>
<summary>Policy server setup</summary>

Put your policy key in local `env.yaml` as `openai_api_key`, then run:

```sh
gym env start --config cookbook/gepa/config.yaml \
  --model-type openai_model --model gpt-4.1-mini --model-url https://api.openai.com/v1 \
  --model-api-key '${openai_api_key}' \
  +policy_model.responses_api_models.openai_model.request_overrides.temperature=0 \
  +policy_model.responses_api_models.openai_model.request_overrides.max_output_tokens=128
```

These model flags override `env.yaml` defaults. Check the head server's unprefixed
`Uvicorn running on ...` line for its address; 11000 is the default, but can change.

</details>

Match `registry_server` at the bottom of `optimize.py` to that running server.
In terminal 2, configure reflection and run the optimizer:

```sh
export OPENAI_BASE_URL='https://api.openai.com/v1'
export OPENAI_API_KEY='<reflection API key>'
export GEPA_REFLECTION_MODEL='openai/<reflection-model-id>'
python -m cookbook.gepa.optimize
```

For an OpenAI-compatible reflection gateway, substitute its URL, key and model ID.
The script runs one proposal on train/validation tasks; test tasks stay held out.

## Output

The run writes to `results/gepa-house-style-dates/search/`:

- `best_prompt.yaml`: the selected prompt for `gym eval run --prompt-config`.
- `search_history.json`: GEPA's candidates and validation scores.

For another run, change `output_dir` at the bottom of `optimize.py` to a fresh path.
Stop Gym with Ctrl-C in terminal 1 when finished.

## Validate

```sh
python -m pytest --pyargs cookbook.gepa -q -o addopts=''
```

These CPU tests use real GEPA, synthetic policy answers and a stub reflector; no paid calls.
For a separate held-out evaluation, use `cookbook/gepa/data/test.jsonl` and follow Gym's
[comparison guide](https://github.com/NVIDIA-NeMo/Gym/blob/main/fern/versions/latest/pages/evaluation/compare-results.mdx).
Use `--agent house_style_dates_simple_agent`. If the registry address is nondefault,
append `++head_server.host=<host> ++head_server.port=<port>` to both collections.

The bundled [reference prompt](best_prompt.yaml) scored **95/96**, versus **29/96**
for the baseline with GPT-4.1 mini. A fresh search may retain the baseline; results vary.
For scheduled/release checks, require 96 graded outcomes per prompt without failures
or masks, at least 90/96 reference successes (23/24 unambiguous), and a gain of at least 48.

To adapt the example, replace the row preparation and feedback dictionary in `evaluate`.
Code and fixture data: Apache-2.0.
