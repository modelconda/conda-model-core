import os

from conda_model_runtime import cli, dispatch


def test_cm_run_verbose_sets_the_env_and_leaves_the_prompt(monkeypatch):
    monkeypatch.setenv(dispatch.VERBOSE_ENV, "0")
    seen = {}
    monkeypatch.setattr(cli, "_self_prefix", lambda: "/prefix")
    monkeypatch.setattr(
        cli,
        "_cmd_run",
        lambda prefix, model, prompt, extra: (
            seen.update(model=model, prompt=prompt, extra=extra) or 0
        ),
    )

    assert cli.main(["run", "tiny", "Name", "--verbose", "colors", "--", "-x"]) == 0

    assert seen == {"model": "tiny", "prompt": "Name colors", "extra": ["-x"]}
    assert os.environ[dispatch.VERBOSE_ENV] == "1"


def test_cm_run_without_verbose_leaves_the_env(monkeypatch):
    monkeypatch.setenv(dispatch.VERBOSE_ENV, "0")
    monkeypatch.setattr(cli, "_self_prefix", lambda: "/prefix")
    monkeypatch.setattr(cli, "_cmd_run", lambda *args: 0)

    assert cli.main(["run", "tiny", "hi"]) == 0
    assert os.environ[dispatch.VERBOSE_ENV] == "0"
