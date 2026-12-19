# Inspect Worker

This folder holds the worker that reads an [Inspect AI](https://inspect.aisi.org.uk/) eval for Gym. `nemo_gym.data.tasks.inspect` starts it in its own Python environment to check that an eval can run and to list its samples as task rows.

## Layout

| Path | Holds |
| --- | --- |
| `inspect_worker/` | The worker. It runs in its own Python environment and imports only the standard library, `inspect_ai` and this folder. |
| `worker-requirements.txt` | The packages of the worker environment. |
| `tests/` | Tests of the worker. Those that run Inspect build a worker environment on first use. |

## Test it

```bash
gym env test +entrypoint=environment_servers/inspect
```
