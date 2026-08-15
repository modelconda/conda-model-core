"""conda-model runtime: the conda-FREE weight-materialization mechanism.

This tiny package is the load-bearing piece that lets conda-model packages work under ANY package
manager (conda, pixi, mamba), not just conda. It holds the ONE step that used to be duplicated in
every model's post-link script -- fetch the declared weights into a shared content-addressed cache
and hardlink them into the env -- consolidated here, tied to the engines (each ``*-engine`` depends
on this package) rather than copied per model.

It imports NO conda. All fetch POLICY (urls, shas, sizes, filenames) lives in the declarative
``conda-model.json`` pointer the model package ships as build content; this package holds only
MECHANISM with zero per-model knowledge. That split is what makes the whole thing forward-compatible:
if a package manager ever adds native weight fetching, ``ensure_weights`` becomes a silent no-op
(it is check-first) and this package can be deleted in one step, returning the engines to pure
metadata.

  * paths.py   -- conda-free cache/root resolution (derive the shared cache from any install prefix)
  * fetch.py   -- streaming, sha-verified, atomic download into the cache (single source of truth)
  * ensure.py  -- ensure_weights(pointer): idempotent, check-first, lazy materialization on RUN
  * exceptions.py -- public pointer and materialization errors
  * gc.py      -- manual cache reclaim for managers that run no uninstall hook (e.g. pixi)
  * cli.py     -- ``conda-model``: the pixi-side run verb ($PREFIX/bin resolver)
"""

from __future__ import annotations

__version__ = "0.1.0"
