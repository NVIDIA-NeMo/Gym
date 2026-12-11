# ocsr resources server

Verifier for optical chemical structure recognition (molecule image to SMILES). Used by the
`ocsr` benchmark (USPTO-OCSR-5719, see `benchmarks/ocsr/README.md`) and usable for any
image-to-SMILES set whose rows carry `verifier_metadata.gold_smiles`.

- **Input row**: `responses_create_params.input` with the image as an `input_image` data URL;
  `verifier_metadata = {"id", "gold_smiles", "source_of_label"?}`; an optional top-level `task_id`.
- **Answer**: read from the last assistant message only, reasoning removed: the last `{"smiles": ...}` JSON
  object; else a `"smiles"` field outside a parsable JSON object; else the last RDKit-valid SMILES in backticks;
  else the whole message when it is one RDKit-valid SMILES string. `format_ok` is 1 only for the JSON object.
- **Reward**: `exact`, RDKit canonical isomeric SMILES equality (0/1).
- **Diagnostics**: `graph` (no stereo), `inchikey`, `tanimoto` (Morgan r=2, 2048), `valid`, `format_ok`,
  `extracted_smiles`.
- **Masking**: a gold label RDKit cannot parse gives `mask_sample=True`, `failure_kind=ocsr:bad_gold`.
- **Stateless**, no external services; RDKit pinned in `pyproject.toml` and `uv.lock`.

`data/example.jsonl` holds 5 RDKit-rendered drug molecules (caffeine, aspirin, paracetamol,
(S)-naproxen, sulfamethoxazole), not benchmark images.
