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

Install a model into an environment, activate it, and run the model with `cm`:

```console
$ conda create -n qwen -c modelconda qwen2.5-0.5b
$ conda activate qwen
$ cm run qwen2.5-0.5b "In one sentence, what is conda?"
```

The packages come from the `modelconda` channel on anaconda.org, which is built against
conda-forge. With [Miniforge](https://conda-forge.org/download/), conda-forge is already the
configured channel. If your conda uses the defaults channel instead, use
`--override-channels -c modelconda -c conda-forge`.

The package manager picks a model's format when it installs it. `cm run --format mlx` checks that
it picked MLX, and stops with an install hint if it didn't. On Apple Silicon:

```console
$ conda create -n qwen-mlx -c modelconda 'qwen2.5-0.5b[build=mlx_*]'
$ conda activate qwen-mlx
$ cm run qwen2.5-0.5b --format mlx "In one sentence, what is conda?"
```

`cm` works the same under pixi, mamba, and micromamba. In a pixi workspace with
`channels = ["modelconda", "conda-forge"]`, run `pixi add qwen2.5-0.5b` and then
`pixi run cm run qwen2.5-0.5b "..."`. The `conda-model` docs cover
[pixi](https://modelconda.github.io/conda-model/pixi/) in more detail.

Recipes live in [modelconda/recipes](https://github.com/modelconda/recipes).

Weights hosted on Hugging Face download anonymously, which Hugging Face rate-limits per IP address.
If `HF_TOKEN` is set, `conda-model-core` sends it to `huggingface.co` and gets your account's
higher limits. It sends the token to no other host.

## Develop

```bash
pixi run --locked --environment dev check
```

`check` runs Ruff, the format check, and the tests. `compat311` and `compat314` run the tests on
the oldest and newest supported Python.

The design is described in
[how it works](https://modelconda.github.io/conda-model/how-it-works/).
