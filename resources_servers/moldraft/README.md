# MolDraft resources server

Tools and grading for [MolDraft](https://arxiv.org/abs/2611.25041): the agent builds `answer.xyz`, the 3D structure a
2D chemical drawing depicts, in an OpenSandbox box, and `verify()` scores it with the released MolDraft v18 verifier.
The benchmark rows, data download and reference results are in [benchmarks/moldraft](../../benchmarks/moldraft/README.md).

## Tools

Named and described as in the paper (Appendix B.1), with the argument names and result formats of the released
session records. The implementations are new.

| tool | what it does |
|---|---|
| `view_png_file` | returns a PNG from the workspace as an image (`tool_output_images`) |
| `bash_kernel` | runs a shell command in the box (Python 3.12 with RDKit, xTB, Open Babel), output capped at the middle |
| `view_molecule` | renders an XYZ file at a chosen rotation and returns the image |
| `constraint_xtb` | GFN2-xTB (or GFN0/GFN1/GFN-FF) optimization with optional distance, angle and dihedral constraints |

## Grading

`verify()` downloads `answer.xyz` from the agent's box, stops that box, and runs `moldraft_verify.py` (MAPPA's
`run_xtb` plus the released `verify_arrays`) in a grading box under the paper's 300 s whole-case watchdog. Grading
boxes are pooled, one verification at a time each, in a fresh directory removed afterwards. A box or provider failure
is retried on a fresh grading box `inconclusive_verification_retries` times, then reported as
`evaluation_completed: false` with `mask_sample: true`. A missing drawing or reference masks the row as `data_error`.

## Configuration

`configs/moldraft.yaml`: `MOLDRAFT_IMAGE` (the image from `Dockerfile`, by digest) is required. `MOLDRAFT_DATA_DIR`
defaults to the directory `benchmarks/moldraft/prepare.py` fills. `MOLDRAFT_VERIFIER_FILE` lets row sets with
absolute media paths reuse the released verifier. Chain a sandbox provider config that binds `sandbox`.

## Tests

`tests/test_app.py` runs anywhere. `tests/test_local_box.py` runs the server end to end on Gym's local provider (needs
the prepared data and xTB plus a Python with MAPPA on the host) or, with `MOLDRAFT_OSB_PROVIDER` naming a provider
yaml, in real OpenSandbox boxes from `MOLDRAFT_IMAGE`. Both skip when their requirements are missing.
