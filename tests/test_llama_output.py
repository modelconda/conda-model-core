from conda_model_runtime.dispatch import _strip_llama_cli_banner


def test_strip_banner_keeps_quoted_answer():
    text = "banner\n> Summarize\nFirst paragraph.\n> A quotation.\nLast paragraph.\n[ Prompt: 1 t/s ]\nExiting...\n"
    assert (
        _strip_llama_cli_banner(text, "Summarize")
        == "First paragraph.\n> A quotation.\nLast paragraph.\n"
    )


def test_strip_banner_preserves_unidentified_or_ambiguous_output():
    for text in (
        "answer\n> A quotation.\nlast line\n",
        "> Hello\nanswer\n> Hello\nlast line\n",
    ):
        assert _strip_llama_cli_banner(text, "Hello") == text
