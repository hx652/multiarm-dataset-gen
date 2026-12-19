# multiarm-dataset-gen

Stateless CLI dataset generator and read-only Viser inspector built on top of `multiarm-world`.

This repository contains **generator code, tests, and minimal examples only**. Real benchmark recipes, suites, scenes, and generated datasets live in external dataset repositories/directories.

## Development Environment

Build the thin derivative container image on top of `multiarm-world:dev`:

```bash
./tools/build-image
```

Run checks and CLI commands inside the container:

```bash
./tools/dev pyright
./tools/dev ruff check src tests
./tools/dev pytest
./tools/dev python3 -m multiarm_dataset_gen --help
```

To expose Viser when running `view`:

```bash
VISER_PORT=8080 ./tools/dev python3 -m multiarm_dataset_gen view ...
```

## Module Layout

- `src/multiarm_dataset_gen/cli.py` — CLI entrypoints (`run`, `dry-run`, `view`, `verify`)
- `src/multiarm_dataset_gen/config.py` — Pydantic v2 models & loaders for `Recipe` and `Suite`
- `src/multiarm_dataset_gen/sampling.py` — Deterministic `sha256` substream RNG, `SamplePlan`, pose/initial-q/obstacle proposals
- `src/multiarm_dataset_gen/generate.py` — Single-sample pipeline (`generate_one`) returning `(Problem, SampleTrace)`
- `src/multiarm_dataset_gen/trace.py` — Pure data records (`WorldTrial`, `GoalTrial`, `SampleOutcome`, `SampleTrace`)
- `src/multiarm_dataset_gen/score.py` — Pure-function projection (`score`, `merge`, `make_report`)
- `src/multiarm_dataset_gen/output.py` — Atomic writers for `manifest.yaml`, `report.yaml`, snapshots, and diagnostic traces
- `src/multiarm_dataset_gen/verify.py` — Independent consumer-side dataset verification
- `src/multiarm_dataset_gen/view.py` — Read-only Viser viewer (recipe / diagnostic point-cloud / sample views)
