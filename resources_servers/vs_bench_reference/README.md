# VS-Bench reference resources server

This verifier delegates strategic reasoning and perception scoring to the
pinned VS-Bench reference source. Gym runs perception scoring in a separate offline verifier sandbox. The board
grades require literal numeric grids of the expected dimensions. See the
[benchmark README](../../benchmarks/vs_bench/README.md) for source identity,
the separately identified KAZ correction, deployment prerequisites, and
scoring limitations.

The Factory reasoning recipe gets its final correctness result from the author's
agent, including its retry loop; it does not call this one-shot reasoning verifier.
The perception recipe does call this server. The reasoning fixtures below validate
the separately exposed one-shot parser, not the complete agent or sandboxed
perception path. Agent-route and sandbox tests cover those distinct contracts.

The verifier fixtures use the real upstream Kuhn Poker action parser. Run:

```bash
gym env test +entrypoint=resources_servers/vs_bench_reference +should_validate_data=true
```

The component's test hook downloads the pinned author source, verifies its archive
checksum and source manifest, and installs a hash-locked minimal dependency set
in an isolated Python 3.10.19 environment. Initial setup requires network access
and `uv`; failures fail the test run. No dataset, model, or perception sandbox is
needed for these reasoning fixtures. This does not provision the full evaluator.
On Linux ARM64, OpenSpiel builds from source and needs a system C++17 compiler;
setup supplies hash-locked CMake 3.29.6 and defaults to `cc`/`c++`, respecting
explicit `CC`/`CXX` overrides. macOS and Linux x86-64 use the available wheels.

The runtime is cached in this component's ignored `.cache/verifier` directory;
set `VS_BENCH_VERIFIER_CACHE` to use a different writable directory. The verifier
reads the completed setup receipt and validates source identity without network
access. Test setup reuses that receipt on subsequent runs. It never installs
dependencies during normal server startup.

For deployed perception, set `VS_BENCH_VERIFIER_IMAGE` to the offline image
containing the pinned author runtime and perception data. The standalone
reasoning-parser fixture accepts `VS_BENCH_AUTHOR_ROOT` and
`VS_BENCH_AUTHOR_PYTHON` as a pair for a provisioned local runtime.
