# Script Layout

Run user-facing commands from the repository root.

| Directory | Purpose |
|---|---|
| `environment/` | Conda setup and dependency diagnostics |
| `assets/` | The public SMART map-token vocabulary download |
| `data/` | WOMD download, cache preparation, and target verification |
| `training/` | AFM pretraining and ERD fine-tuning |
| `evaluation/` | Validation and WOSAC archive generation |
| `benchmarks/` | Optional performance measurements |
| `examples/` | Minimal standalone examples |
| `internal/` | Shared implementations used by the public shell commands |

The recommended commands are documented in the main `README.md`. Files under
`internal/` are implementation details and normally should not be called
directly.

## Options and Verification

- Add `--help` to any public script to see optional overrides. The one
  exception is `data/download_womd.sh`, which takes no options and starts the
  download as soon as it runs.
- Run `make test` for the public test suite; no dataset or GPU is required.
- Run `make ci` for tests, privacy and license checks, citation validation, linting and compilation.
- `make test` and `make ci` need the development dependencies, which the
  README's plain setup command does not install. Install them once with
  `./scripts/environment/setup.sh --dev` (or `make setup`).
- If setup fails, run
  `./scripts/environment/doctor.sh --workflow setup --strict-dependencies`.
