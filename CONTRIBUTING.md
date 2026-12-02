# Contributing to NablaMimic

Thank you for contributing. Everything in this repository is public, so every change follows the rules below.

## Rules

1. Only configs, scripts and docs that may be published as they are. Library code, technique blocks, options and
   evaluation protocols are contributed to nablapo (<https://github.com/sailab-ai/NablaPO>, its `CONTRIBUTING.md`).
2. A config enters `configs/` only when a public paper states it, and references only configs nablapo ships.
3. No machine paths, host names, user names, job ids or private commit hashes in docs, configs, results or commit
   messages. Results record repository-relative paths and provenance.
4. No generated-by lines, tool co-author trailers or links to tool sessions in commits, pull requests or files.
5. English only. Report measured numbers only, with provenance (library version, config, data version, GPU, date).
6. No file over 10 MiB, and no checkpoints, logs, datasets or dataset derivatives in git.
7. Add a line under "Unreleased" in `CHANGELOG.md` for every user-visible change.

## Before you push

```bash
pip install -e ".[jax]"
for f in $(git ls-files 'configs/*.toml'); do python -c "import sys; from nablapo.config import resolve; resolve(sys.argv[1])" "$f"; done
```

## Pull requests

Pull requests are reviewed and merged as submitted, without rewriting authorship. Describe what changes, how it was
tested, and whether results change bitwise.
