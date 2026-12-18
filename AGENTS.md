# AGENTS.md

Guidance for AI agents working in this repository.

## What lives here

`src/conda_model_core/` is `conda-model-core` (command `cm`). `schemas/` holds the pointer and
engine descriptor JSON Schemas. The recipe lives in `modelconda/recipes`.

## Dependencies point one way

Adapters, applications, and the `conda-model` plugin import `conda-model-core`. It never imports
them, and it never imports conda. It finds engine adapters through installed engine descriptors
and runs them as `python -I -m <module>` in the target environment.

## Stable names in 0.2

Adapters and applications depend on `conda-model-core >=0.2,<0.3` and import the names listed in
[how it works](https://modelconda.github.io/conda-model/how-it-works/#where-the-code-lives-and-the-plugincore-split).
Keep them working for every 0.2 release. A breaking change to one of them needs a new minor
series, and the recipes repository then bumps the range in every recipe that carries it.

The version comes from the git tag through setuptools-scm.

Run `pixi run --locked --environment dev check` before every commit.

## Safety rules that do not change

- A pointer for a format that a Python engine loads (`safetensors`, `diffusers`) may not list `.py`
  files. The validator rejects them, so `trust_remote_code` can never run pointer content.
- Weights are verified against the pinned size and SHA-256 before an engine sees them.
- Cache cleanup only touches directories with a valid ownership marker.
