import io
import re
from hashlib import sha256

REVISION = "1" * 40
DIGEST = "2" * 64
ANSI_STYLE = re.compile(r"\x1b\[[0-9;]*m")


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def file_entry(filename, payload=None, *, revision=REVISION):
    return {
        "filename": filename,
        "source_url": f"https://example.invalid/{revision}/{filename}",
        "source_sha256": DIGEST if payload is None else sha256(payload).hexdigest(),
        "size_bytes": 4_683_074_240 if payload is None else len(payload),
    }


def pointer(files=None, **overrides):
    files = [file_entry("model.gguf")] if files is None else files
    result = {
        "schema_version": 2,
        "model_id": "example-model",
        "format": "gguf",
        "quant": "q4_k_m",
        "engine": "llamacpp-engine",
        "task": "text-generation",
        "license": "Apache-2.0",
        "source_revision": REVISION if files else "main",
        "weights_subpath": files[0]["filename"] if len(files) == 1 else "",
        "files": files,
    }
    result.update(overrides)
    return result
