# Competitive Coding Resources Server

### Overview
Verifies competitive programming solutions by executing submitted code against unit tests. The server consumes agent trajectories and returns a reward based on whether the assistant's code produces the correct outputs for given test inputs.

The dataset is in preparation and the example data can be found in `data/example.jsonl`.

### Input schema
- `responses_create_params`: OpenAI Responses create params
  - Use only a user message with the problem statement and instructions (e.g., "You are an expert competitive programmer...").
  - `verifier_metadata` (required):
    - `unit_tests` (required): dict with `inputs` and `outputs` arrays containing test cases.
      - `type` (optional): `unit-tests` (the default) or `assertions`.
      - `inputs`: list of strings representing stdin input for each test case
      - `outputs`: list of strings representing expected stdout output for each test case
      - With `type: assertions`, `tests` replaces `inputs` and `outputs`: one Python statement each, usually an
        assert, run in order after the candidate's code. [Assertion tests](#assertion-tests) lists the forms the
        server accepts.
    - `resource_limits` (optional): the task's own limits. Each applies on its own; one left out keeps the server's.
      - `time_limit_s`: seconds per test case, or for all assertions together; fractions allowed.
        Default: `unit_test_timeout_secs`.
      - `memory_limit_mb`: memory for the candidate, see [Test execution](#test-execution). Default: none
        beyond the fixed 4 GiB guard for unit tests, 4096 MB for assertions.

**Notes**
- All test cases must pass for a solution to receive a reward of 1.0
- Failed test cases result in a reward of 0.0 with detailed error information

### Test execution
Every candidate runs in a sandbox using the LiveCodeBench harness: a per-test
timer of the time limit, 4 GiB `RLIMIT_DATA` and `RLIMIT_STACK`, and disabled destructive builtins.
The stack limit cannot exceed the provider's hard limit. The overall deadline is
`(time_limit + 1) * num_tests + 5` seconds, plus one time limit for compilation when the task sets `time_limit_s`.
With the server setting `unit_test_timeout_secs: 0`, the per-case timer is disabled and the overall deadline still
applies. The response then reports `limits.time_limit_s` as null. An explicit task time limit must be positive.

Unit tests separate running from grading. The sandbox receives the candidate and the test inputs, never the
expected outputs. It runs each test in a new process that holds only that test's input: the candidate is compiled
there, with its module-level code, and run once. The process returns what the candidate printed or, for
`fn_name` tasks, its return value as JSON with tags for the types JSON lacks (`plain_values.py`). The server rebuilds
the value with its own type (a dict with int keys, a tuple, a `Decimal` or `Fraction`, a complex number, a NumPy
scalar or array with its dtype and shape, a masked array with its mask, a character array) and compares the outputs with the expected ones
(`lcb_integration/grading.py`) using the harness's own comparisons, so they reach the verdicts they reached in the
candidate's process: a one-element array equals `[1]`, and comparing a longer one is a runtime error (`-4`). A
returned object that is not plain data, such as one with its own `__eq__`, cannot compare equal to anything. A
printed number too large for the decimal tolerance gives `[-4]` with `Error during testing`. A test's own state, such
as a `Solution` instance, does not carry over to the next test. The sandbox cannot tell a wrong answer from a right
one, so it runs every test unless one fails to produce an output; an
output over 32 MiB, or over 256 MiB for all tests, is graded as a wrong answer.

A task's `memory_limit_mb` also caps address space (`RLIMIT_AS`) in each test's process at its size before the
test (harness, NumPy and that test's input) plus `memory_limit_mb`. The harness's stdin copies, about 11 times the
input, count against it. `metadata.memory` records the baseline and cap; without Linux's `/proc` the sample is masked.
A fresh sandbox of this server's own gets the task's `memory_limit_mb` plus 2 GiB; the verifier's group the
Environment Server lends has the memory its pairing's `verifier_sandbox.resources` sets, so set it above the largest
task's.

Confirmed timeouts return `-3`. `metadata.stage` identifies `compilation` (including module initialization),
`test`, `preparation`, or the overall `grading` deadline. A test's process that exits without a result returns
`-1` for every test with stage `worker` and its `exit_code`; it is not reported as a timeout.

#### Assertion tests
The server splits each assertion test before any sandbox starts (`task_data.split_assertion_test`): the sandbox
gets the candidate's side of each `assert`, and the server keeps the expected value. The sandbox runs the
candidate's code, then each test in order in one `__main__` module, under one timer and the same memory cap
(`assertion_harness/check.py`). For each assert it evaluates the candidate's side and returns the value as JSON,
encoded as for `fn_name` tasks. The server rebuilds the value and judges it (`assertion_harness/grading.py`), so the
sandbox never returns a verdict. A value that is not plain data, such as an object with its own `__eq__`, fails its
test; a subclass of a built-in type, such as `Counter` or a named tuple, arrives as its base type (a NumPy matrix as
an array), and a NumPy value keeps its dtype, so `numpy.bool_(True) is True` stays false. A masked array keeps its
mask, so a missing value equals nothing, and a character array still ignores trailing whitespace. The
sandbox runs every test unless one raises or times out, and a candidate that exits before the last test fails with
`-4`. The result lists `True` up to the first failure and then that failure's code (`-1` compile, `-2` assertion,
`-3` time, `-4` runtime).

Each test is one statement of one of these forms, with the expected value written in the test as a constant:

| Form | Example | Judged |
|---|---|---|
| A comparison with a constant on either side: `==`, `!=`, `<`, `<=`, `>`, `>=`, `in`, `not in` | `assert f(1) == [1, 2]` | On the server, with Python's operator |
| `is` or `is not` with `True`, `False` or `None`, on either side | `assert f() is None` | On the server |
| `math.isclose`, `isclose`, or a name the tests give it (`import math as m`, `from math import isclose as near`, `m = math`), with constant `rel_tol` or `abs_tol`, as the whole condition | `assert math.isclose(f(10), 4188.79, rel_tol=1e-3)` | On the server; the sandbox only looks up the function the test names |
| `abs(<candidate> - <constant>)` `<` or `<=` a number | `assert abs(f() - 0.3) < 1e-9` | On the server |
| `not` before any form above | `assert not math.isclose(f(), 1.0)` | On the server |
| Truthiness | `assert is_prime(7)`, `assert not is_prime(4)` | On the server, from the returned value |
| Constants only | `assert True` | On the server; nothing runs in the sandbox |
| Setup: an assignment to names, a call, or an import | `s = Solution()`, `s.add(1)`, `import math` | Passes unless it raises in the sandbox |

The candidate's side is names, attributes, subscripts and calls, with arguments that are constants or such
expressions: `Solution().twoSum(nums, 9)`, `f(*args)`, `f()[1:]`. A constant is a literal; a list, tuple, set or
dict of constants; a number with `+` or `-`; or `set`, `frozenset`, `tuple`, `list`, `sorted` or `float` applied to
constants, such as `float('inf')`. An assert's message is never evaluated.

The server relies on Python's built-in `abs` for tolerance checks and on the constructors above for constants.
If a setup statement rebinds one of these names, a comparison that needs that built-in fails validation.
For example, after `from math import fabs as abs`, the server cannot safely judge `assert abs(f() - 3) < 0.01`.
A wildcard import from an unknown module can also replace these names. An explicit import such as
`from builtins import abs` restores the built-in.

Any other test fails validation, for example a comparison of two calls, arithmetic on the candidate's value
(`assert f() % 10 == 3`), a chained comparison, `and` or `or`, a loop, a function definition, or a test nested too
deeply for the server to split, such as a chain of hundreds of attributes. So does a test that uses `math.isclose`
or the `math` module in any other way, since `math.isclose` could then be called in the sandbox with the expected
value: `assert math.isclose(f(), 1.0) == True`, `near = functools.partial(math.isclose, abs_tol=0.1)` or
`near = getattr(math, "isclose")`. The module and its functions lead back to it through `math.__dict__` and
`math.sqrt.__self__`, so a test may use the module only through its public attributes, such as `math.pi`, may only
call or rename a function from math, such as `math.sqrt`, or `sin` after `from math import sin`, and may import only
public names from math. A star import from another module, such as `from numpy import *`, may rebind any name the
tests gave `math.isclose` or the module, and the server cannot tell which, so a test that uses one of them after it
fails validation until the tests import it again by name. A dataset row with one fails to load, and at verify time
the sample is masked with `failure_kind: verifier_error` before any sandbox starts.

Only the assert's own comparison runs on the server. A comparison that the candidate's side makes itself runs in the
candidate's process, where the candidate's code can replace it: write `assert f(x) == [1, 2]`, not
`assert numpy.array_equal(f(x), [1, 2])` or `assert f(x).startswith("ab")`. Once the tests bind `isclose` or `math`
to another module's, as `from numpy import isclose` does, a call through that name is such an ordinary call, with
that module's tolerances. The server follows only `import` statements and renames, so `math` loaded any other way,
such as with `importlib.import_module("math")`, is an ordinary module too. For the same reason a truthiness test or a
setup statement passes whenever the candidate's code returns a truthy value or does not raise.

The tests' code is compiled before the candidate's memory baseline is measured, so test fixtures do not count
against its memory allowance. A step that does not compile, or a failure to set up the child process, makes the
runner fail and verification mask the sample with `failure_kind: verifier_error`. Candidate syntax errors remain
ordinary compilation failures.

### Running unit tests in a sandbox
Configure a [sandbox provider](https://docs.nvidia.com/nemo/gym/main/infrastructure/sandbox)
and a runtime image before starting the server. Set `sandbox_provider` and `sandbox_config.image` on the
code_gen Resources Server. It declares that image for the Environment Server's verifier group and uses the
same image for direct verification.
The shipped Environment Server admits up to 8 episodes per worker (`max_concurrent_episodes`), so at most 8
verifier groups per worker can grade at once. Excess episodes wait at admission for up to 6 hours. Size the
limit for the CPUs and memory available to concurrent grades, including any other Environment Server workers.
`num_processes` separately limits fresh sandboxes that a code_gen worker starts for direct verification.

For a custom tool-free pairing, replace the Environment Server's `sandbox_provider` and `sandbox_config`
with `verifier_sandbox`. Put the provider in `verifier_sandbox.provider` and the grader's CPU, memory, and
TTL in the same block. The stock Simple Agent calls the model from the Agent Server process. Use tool-free
rows and omit tool grants and agent context. The Environment Server starts one group immediately before
`/verify` and stops it after grading. The provider must be able to lend the group and enforce the verifier's
fixed `no_network` policy. Docker, OpenSandbox, and E2B advertise this policy. The shipped pairing rejects
providers that cannot enforce it, including Enroot, Apptainer, and bwrap.
The group starts even for an empty response that would score zero. A provider startup failure at this point
makes the episode retryable. With checkpointing enabled, an unfinished episode with a planned group replays from
its input after a crash. Verification retries must preserve the resources session cookie to reach the same worker.
For a lent sandbox, a retry waits for the original grade or reuses its result until the owner closes the
resources session. A late request for a closed or missing session is masked. Cancelling an HTTP request
leaves the original grade running. `unit_tests_time_taken` includes borrowing and any wait on the original grade.

**Migration from Ray:** the Ray execution backend and dependency have been removed. Existing
`app.py` configurations must supply a sandbox provider and image; there is no local-worker fallback.
`sandbox_app.py` remains a compatibility entrypoint for existing sandbox configurations and runs
the same sandbox-only server. Other Gym environments that use Ray are unaffected.

Where each part runs:

| Files | Where they run |
|---|---|
| `sandbox/sandbox_runner.py` | Only in the sandbox; uploaded with every verification. |
| `lcb_integration/__init__.py`, `correctness.py`, `testing_util.py` | The unit-test harness, uploaded next to the runner in each sandbox. |
| `lcb_integration/grading.py` | Only in the Gym server: compares the outputs the sandbox returns with the expected outputs, using the comparisons in `testing_util.py`. |
| `assertion_harness/__init__.py`, `check.py` | The assertion harness, uploaded the same way. |
| `assertion_harness/grading.py` | Only in the Gym server: judges the values the sandbox returns against the expected values that `task_data.py` kept when it split the tests. |
| `sandbox_limits.py` | Task memory limits for both harnesses, uploaded the same way. |
| `plain_values.py` | Encodes returned values in the sandbox and decodes them in the Gym server, for both harnesses; uploaded the same way. |
| `sandbox/Dockerfile` | Builds the sandbox image; not uploaded. |
| Everything else, including the server entrypoints and `sandbox_execution.py` (which does the upload) | Only in the Gym server. |

1. Build and push the runtime image. It uses the same uv-managed CPython build as this server's
   environment, and the same numpy, scipy and pandas versions, which candidates can import. With
   per-test time limits, a slower interpreter build turns borderline passes into failures:

   ```bash
   docker build --platform linux/amd64 -t <registry>/code-gen-verifier:<tag> resources_servers/code_gen/sandbox
   docker push <registry>/code-gen-verifier:<tag>
   ```

2. Add a provider config:

   ```bash
   export CODE_GEN_SANDBOX_IMAGE=<registry>/code-gen-verifier:<tag>
   gym env start \
       --model-type openai_model \
       --config resources_servers/code_gen/configs/code_gen.yaml \
       --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
       ++code_gen.resources_servers.code_gen.sandbox_provider=sandbox
   ```

   Or put the same settings in a config file passed after the server config:

   ```yaml
   # code_gen_sandbox.yaml
   # gym env start --model-type openai_model --config resources_servers/code_gen/configs/code_gen.yaml --config code_gen_sandbox.yaml
   config_paths:
     - nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml

   code_gen:
     resources_servers:
       code_gen:
         entrypoint: app.py
         sandbox_provider: sandbox
         sandbox_config:
           image: <registry>/code-gen-verifier@sha256:<digest>
   ```

   The server and parent Gym CLI do not require the `ray` extra.

   Keys left out keep the server's defaults below.

   `num_processes` then caps the sandboxes code_gen starts itself, so size it to what the provider
   can run at once rather than to Ray CPUs. The default `sandbox_config` allows up to 1 CPU and 6 GiB of memory,
   above the 4 GiB `RLIMIT_DATA`, so a memory-hungry candidate fails its test instead of getting the
   whole sandbox killed. Unlike a Ray task's CPU, that CPU is a limit, not a reservation, and the
   per-test time limits are wall-clock. The default `sandbox_config.provider_options.network_policy`
   is an OpenSandbox option that denies all egress. Other providers need their own setting (Docker's
   `network: none`), and Daytona, E2B and OpenShell reject the key, so remove it for them.

A failure of the sandbox itself, not of the candidate, returns `mask_sample: true` with
`failure_kind` set to `provider_unavailable` (the sandbox could not start) or `verifier_error` (the
runner failed or produced no valid result), and `failure_reason` holding the details. Gym's
aggregate metrics leave masked samples out; whether training skips them is up to the trainer.

### Example of rollouts and usage

```bash
# Running the server
gym env start \
    --model-type openai_model \
    --resources-server code_gen \
    --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml

# Collect rollouts from example problems
gym eval run --no-serve \
    --agent code_gen_simple_agent \
    --input resources_servers/code_gen/data/example.jsonl \
    --output resources_servers/code_gen/data/example_rollouts.jsonl \
    --limit null
```

## Licensing information
Apache 2.0
