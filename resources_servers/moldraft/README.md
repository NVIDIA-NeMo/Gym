# MolDraft resources server

Tools and grading for [MolDraft](https://arxiv.org/abs/2611.25041): the agent builds `answer.xyz`, the 3D structure a
2D chemical drawing depicts, in an OpenSandbox box, and `verify()` scores it with the released MolDraft v18 verifier.
Data, setup and run commands are in [benchmarks/moldraft](../../benchmarks/moldraft/README.md).

## Tools

| tool | what it does |
|---|---|
| `view_png_file` | returns a PNG from the workspace as an image (`tool_output_images`) |
| `bash_kernel` | runs a shell command in the box (Python 3.12 with RDKit, xTB, Open Babel) |
| `view_molecule` | renders an XYZ file at a chosen rotation and returns the image |
| `constraint_xtb` | GFN2-xTB (or GFN0/GFN1/GFN-FF) optimization with optional distance, angle and dihedral constraints |

Reward is `1.0` when the verifier passes `answer.xyz`, else `0.0`. A box or provider failure during grading is masked
(`mask_sample: true`), not scored `0.0`.

## Configuration

`configs/moldraft.yaml`: `MOLDRAFT_IMAGE` (the image from `Dockerfile`, by digest) is required. `MOLDRAFT_DATA_DIR`
defaults to the directory `benchmarks/moldraft/prepare.py` fills. Chain a sandbox provider config that binds `sandbox`.
