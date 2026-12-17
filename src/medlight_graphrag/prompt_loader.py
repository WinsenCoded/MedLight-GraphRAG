"""Loader for versioned YAML prompts and clinical taxonomies."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parents[2] / "prompts" / "prompts.yaml"
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


class PromptRegistry:
    """Loads and renders versioned prompts from prompts/prompts.yaml."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else DEFAULT_PROMPTS_PATH
        with self.path.open("r", encoding="utf-8") as f:
            self._data: dict[str, Any] = yaml.safe_load(f)

    @property
    def version(self) -> str:
        return str(self._data.get("version", "1.0.0"))

    @property
    def clinical_tags(self) -> list[str]:
        return list(self._data.get("clinical_tags_taxonomy", []))

    @property
    def entity_types(self) -> list[str]:
        return list(self._data.get("umls_entity_types", []))

    def render(self, prompt_id: str, **kwargs: Any) -> str:
        template = str(self._data["prompts"][prompt_id]["template"])
        defaults = {
            "entity_types": ", ".join(self.entity_types),
            "clinical_tags": ", ".join(self.clinical_tags),
        }
        merged = {**defaults, **kwargs}

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            return str(merged[key]) if key in merged else match.group(0)

        return _PLACEHOLDER_RE.sub(_replace, template)
