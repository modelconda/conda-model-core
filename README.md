# conda-model-core

Fetch, verify, and run conda model packages. A model package installs a small pointer to its
weights. `conda-model-core` reads that pointer, downloads the weights on first use, checks them
against the pinned sizes and SHA-256 digests, and hands them to the engine the pointer names.

It has no third-party dependencies and doesn't import conda, so its `cm` command works the same
under conda, pixi, mamba, and micromamba. Engines, adapters, and applications depend on it.
The [`conda-model`](https://github.com/modelconda/conda-model) plugin adds `conda model` commands on
top.

`schemas/` holds the JSON Schemas for model pointers and engine descriptors.

## Use it

```console
$ pixi add qwen2.5-0.5b
$ pixi run cm run qwen2.5-0.5b "In one sentence, what is conda?"
```

The package manager picks a model's format when it installs it. `cm run --format mlx` checks that
it picked MLX, and stops with an install hint if it didn't:

```console
$ pixi exec -c modelconda -c conda-forge -s 'qwen2.5-0.5b[build=mlx_*]' -- \
    cm run qwen2.5-0.5b --format mlx "In one sentence, what is conda?"
```

The packages come from the `modelconda` channel on anaconda.org, which is built against
conda-forge. A pixi workspace needs both channels: `channels = ["modelconda", "conda-forge"]`.
Recipes live in [modelconda/recipes](https://github.com/modelconda/recipes).

## Develop

```bash
pixi run --locked --environment dev check
```

`check` runs Ruff, the format check, and the tests. `compat311` and `compat314` run the tests on
the oldest and newest supported Python.

The design is described in
[how it works](https://modelconda.github.io/conda-model/how-it-works/).
