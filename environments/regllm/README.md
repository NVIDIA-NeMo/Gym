# regllm

Financial-regulation questions built by [regllm](https://github.com/esploro-group/regllm) from regulation text.
The model answers each question in one turn. The reply is scored by a deterministic grader on three things: the
right Yes/No verdict, naming the cited provisions, and recall of the reference text.

- Integration profile: `custom-gym-verifier`
- Scorer: `resources_servers/regllm` (see its README for the reward and the data)
- Agent: `simple_agent`, single turn, no tools

The five example rows are committed in `resources_servers/regllm/data/example.jsonl`. Generate the train and
validation splits with regllm, as the resources server's README describes.
