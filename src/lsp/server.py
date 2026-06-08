"""
Language Server Protocol (LSP) server for Python autocomplete.

Implements the textDocument/completion request using the MoE-LoRA model.
Compatible with any LSP client: VS Code, Neovim, Emacs, etc.

Start with:
    python -m src.lsp.server --port 2087

Or configure as a VS Code extension language server pointing to this process.
"""

from __future__ import annotations

import re
import logging
import asyncio
import argparse
from pathlib import Path

from lsprotocol import types as lsp
from pygls.server import LanguageServer

logger = logging.getLogger(__name__)

ML_IMPORT_RE = re.compile(
    r"\b(torch|tensorflow|keras|sklearn|numpy|np|pd|pandas|scipy|matplotlib)\b"
)


# ---------------------------------------------------------------------------
# Domain detection from document context
# ---------------------------------------------------------------------------

def detect_domain_from_document(text: str) -> str:
    """Infer ML domain from visible imports and symbol usage in the document."""
    torch_hits = len(re.findall(r"\b(torch|tensorflow|keras|sklearn)\b", text))
    numpy_hits = len(re.findall(r"\b(numpy|np|pd|pandas|scipy|matplotlib)\b", text))
    if torch_hits > numpy_hits and torch_hits > 0:
        return "torch_sklearn"
    if numpy_hits > 0:
        return "numpy_pandas"
    return "general"


def extract_prefix(text: str, position: lsp.Position) -> str:
    """Extract the code context up to the cursor position."""
    lines = text.splitlines(keepends=True)
    # Collect all lines before the cursor line
    prefix_lines = lines[:position.line]
    # Add partial current line up to cursor character
    if position.line < len(lines):
        prefix_lines.append(lines[position.line][:position.character])
    prefix = "".join(prefix_lines)
    # Return last 512 characters to fit context window
    return prefix[-512:]


# ---------------------------------------------------------------------------
# LSP Server
# ---------------------------------------------------------------------------

class PythonAutocompleteServer(LanguageServer):
    """
    LSP server that wraps the MoE-LoRA completion model.

    The model is loaded lazily on first completion request so the
    server starts instantly.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._model = None
        self._model_dir: str | None = None
        self._max_completions: int = 10
        self._min_confidence: float = 0.05

    def configure(
        self,
        model_dir: str,
        max_completions: int = 10,
        min_confidence: float = 0.05,
    ) -> None:
        self._model_dir     = model_dir
        self._max_completions = max_completions
        self._min_confidence  = min_confidence

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        if self._model_dir is None:
            logger.warning("No model directory configured — completions disabled.")
            return
        try:
            from src.models.moe_model import MoELoRAModel
            import yaml, os

            with open("configs/config.yaml") as f:
                cfg = yaml.safe_load(f)

            adapter_names = [
                d["name"] for d in cfg["lora"]["domains"].values()
            ]
            adapter_dirs = [
                str(Path(self._model_dir) / name) for name in adapter_names
            ]

            self._model = MoELoRAModel(
                base_model_id=cfg["lora"]["base_model"],
                adapter_dirs=adapter_dirs,
                top_k=cfg["moe"]["top_k"],
            )
            gating_path = Path(self._model_dir) / "gating.pt"
            if gating_path.exists():
                self._model.load_gating(str(gating_path))

            logger.info("MoE-LoRA model loaded from %s", self._model_dir)
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            self._model = None

    def get_completions(self, prefix: str, domain: str) -> list[tuple[str, float]]:
        self._ensure_model()
        if self._model is None:
            return []
        try:
            results = self._model.complete(
                prompt=prefix,
                max_new_tokens=20,
                num_return=self._max_completions,
            )
            return [(text, score) for text, score in results if score >= self._min_confidence]
        except Exception as exc:
            logger.error("Completion error: %s", exc)
            return []


# ---------------------------------------------------------------------------
# LSP handlers
# ---------------------------------------------------------------------------

server = PythonAutocompleteServer("python-autocomplete-lsp", "v1.0")


@server.feature(lsp.TEXT_DOCUMENT_COMPLETION)
def completions(
    ls: PythonAutocompleteServer,
    params: lsp.CompletionParams,
) -> lsp.CompletionList:
    doc = ls.workspace.get_text_document(params.text_document.uri)
    text   = doc.source
    prefix = extract_prefix(text, params.position)
    domain = detect_domain_from_document(text)

    candidates = ls.get_completions(prefix, domain)

    items = []
    for rank, (completion_text, score) in enumerate(candidates):
        if not completion_text:
            continue
        items.append(
            lsp.CompletionItem(
                label=completion_text,
                kind=lsp.CompletionItemKind.Text,
                detail=f"MoE-LoRA [{domain}] score={score:.3f}",
                sort_text=f"{rank:04d}",
                insert_text=completion_text,
                documentation=lsp.MarkupContent(
                    kind=lsp.MarkupKind.Markdown,
                    value=(
                        f"**Python Autocomplete LSP**\n\n"
                        f"- Domain: `{domain}`\n"
                        f"- Confidence: `{score:.4f}`\n"
                        f"- Rank: `{rank + 1}`"
                    ),
                ),
            )
        )

    return lsp.CompletionList(is_incomplete=False, items=items)


@server.feature(lsp.INITIALIZE)
def on_initialize(ls: PythonAutocompleteServer, params: lsp.InitializeParams):
    logger.info("LSP client connected: %s", params.client_info)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Python Autocomplete LSP Server")
    parser.add_argument("--host",            default="127.0.0.1")
    parser.add_argument("--port",            default=2087, type=int)
    parser.add_argument("--model-dir",       default="results/models")
    parser.add_argument("--max-completions", default=10, type=int)
    parser.add_argument("--min-confidence",  default=0.05, type=float)
    parser.add_argument("--log-level",       default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    server.configure(
        model_dir=args.model_dir,
        max_completions=args.max_completions,
        min_confidence=args.min_confidence,
    )

    logger.info("Starting LSP server on %s:%d", args.host, args.port)
    server.start_tcp(args.host, args.port)


if __name__ == "__main__":
    main()
