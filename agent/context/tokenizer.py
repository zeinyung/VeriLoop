"""Explicitly provisioned, hash-pinned official V4.1 text counter. No runtime network."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from agent.errors import TokenizerError

MANIFEST = json.loads(Path(__file__).with_name("tokenizer_manifest.json").read_text("utf-8"))


def provision(directory: Path, source_directory: Path | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for remote, digest in MANIFEST["files"].items():
        url = (
            f"https://huggingface.co/{MANIFEST['repository']}/resolve/"
            f"{MANIFEST['revision']}/{remote}"
        )
        if source_directory is not None:
            body = (source_directory / Path(remote).name).read_bytes()
        else:
            with urlopen(url, timeout=60) as response:  # noqa: S310 - fixed official HTTPS host
                body = response.read()
        if hashlib.sha256(body).hexdigest() != digest:
            raise TokenizerError("official tokenizer resource digest mismatch")
        target = directory / Path(remote).name
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(body)
        temporary.replace(target)


class OfficialCounter:
    version = MANIFEST["revision"]

    def __init__(self, directory: Path) -> None:
        try:
            from tokenizers import Tokenizer

            for remote, digest in MANIFEST["files"].items():
                body = (directory / Path(remote).name).read_bytes()
                if hashlib.sha256(body).hexdigest() != digest:
                    raise TokenizerError("tokenizer resource hash mismatch")
            spec = importlib.util.spec_from_file_location(
                "aca_pinned_encoding", directory / "encoding.py"
            )
            if spec is None or spec.loader is None:
                raise TokenizerError("official encoding module unavailable")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.render = module.encode_messages
            self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
            # Treat even template controls as ordinary BPE in this second pass.
            # max(two counts) avoids interpreting literal controls in untrusted text
            # as cheap special tokens; it is a conservative local count, not API exactness.
            raw = json.loads((directory / "tokenizer.json").read_text("utf-8"))
            raw["added_tokens"] = []
            raw["post_processor"] = None
            self.ordinary = Tokenizer.from_str(json.dumps(raw))
        except (OSError, ImportError, ValueError) as exc:
            raise TokenizerError(
                "official tokenizer unavailable; provision resources explicitly"
            ) from exc

    def text_tokens(self, text: str) -> int:
        return len(self.ordinary.encode(text, add_special_tokens=False).ids)

    def count(self, payload: dict[str, Any]) -> int:
        if payload["model"] not in MANIFEST["models"]:
            raise TokenizerError("model has no pinned official tokenizer profile")
        if "input" in payload:
            messages = [
                {
                    "role": "system",
                    "content": payload["instructions"],
                    "response_format": payload["text"]["format"],
                },
                *payload["input"],
            ]
            thinking = payload["reasoning"]["effort"] != "none"
        else:
            messages = [dict(m) for m in payload["messages"]]
            if payload.get("tools"):
                messages[0]["tools"] = payload["tools"]
            thinking = payload["thinking"]["type"] == "enabled"
        if any(not isinstance(m.get("content", ""), (str, type(None))) for m in messages):
            raise TokenizerError("text tokenizer does not support multimodal requests")
        try:
            rendered = self.render(messages, thinking_mode="thinking" if thinking else "chat")
            return max(
                self.text_tokens(rendered),
                len(self.tokenizer.encode(rendered, add_special_tokens=False).ids),
            )
        except (ValueError, AssertionError, KeyError, TypeError) as exc:
            raise TokenizerError("official request rendering failed") from exc


@lru_cache(maxsize=4)
def official_counter(directory: Path) -> OfficialCounter:
    return OfficialCounter(directory.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Install fixed official tokenizer resources explicitly"
    )
    parser.add_argument("--install", type=Path, required=True)
    parser.add_argument("--from-directory", type=Path)
    args = parser.parse_args()
    provision(args.install, args.from_directory)
