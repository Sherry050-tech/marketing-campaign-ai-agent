"""Cached multimodal creative inspector for JPG images and MP4 videos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel

from llm_client import BaseLLMClient


DEFAULT_CACHE_PATH = Path(__file__).resolve().parent / "cache" / "creative_cache.json"
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


class CreativeInspectionSchema(BaseModel):
    media_type: str
    summary: str
    visible_text: list[str]
    key_elements: list[str]
    opening_hook: Optional[str] = None
    timestamp_highlights: list[str]
    language_detected: Optional[str] = None


INSPECT_IMAGE_PROMPT = (
    "Inspect this marketing ad image factually. Report only what is directly visible: "
    "main subject/scene, all legible on-screen text/offers/CTAs, key visual elements, and detected language. "
    "Leave opening_hook null and timestamp_highlights empty."
)

INSPECT_VIDEO_PROMPT = (
    "Inspect this marketing ad video factually. Report the opening hook (first 0-3s), "
    "key scenes with exact MM:SS-MM:SS timestamps (especially product demos, offers, or phone/app shots), "
    "all legible on-screen text/captions/CTAs, and detected language. Do not invent unseen details."
)


class CreativeInspector:
    """Inspects image/video assets via BaseLLMClient with persistent JSON caching by media_path."""

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        dataset_dir: Optional[Path] = None,
        cache_path: Optional[Path] = None,
        cache_only: bool = False,
    ) -> None:
        self.llm_client = llm_client
        self.dataset_dir = Path(dataset_dir) if dataset_dir else DEFAULT_DATASET_DIR
        self.cache_path = Path(cache_path) if cache_path else DEFAULT_CACHE_PATH
        self.cache_only = cache_only
        self._cache: Dict[str, Dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> Dict[str, Dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def inspect(self, media_path: Optional[str], case_id: str = "creative_cache") -> Dict[str, Any]:
        if not media_path:
            return {"status": "no_media", "media_path": None}

        if media_path in self._cache:
            return self._cache[media_path]

        full_path = self.dataset_dir / media_path
        if not full_path.exists():
            entry = {
                "status": "missing_file",
                "media_path": media_path,
                "error": f"File not found at {media_path}",
            }
            self._cache[media_path] = entry
            self._save_cache()
            return entry

        if self.cache_only or self.llm_client is None:
            return {"status": "uninspected", "media_path": media_path}

        ext = full_path.suffix.lower()
        prompt = INSPECT_VIDEO_PROMPT if ext == ".mp4" else INSPECT_IMAGE_PROMPT
        resp = self.llm_client.inspect_media(
            media_path=full_path,
            prompt=prompt,
            response_schema=CreativeInspectionSchema,
            case_id=case_id,
        )
        entry = {
            "status": "inspected",
            "media_path": media_path,
            "model": resp.model,
            "details": resp.parsed_json or {"raw": resp.text},
        }
        self._cache[media_path] = entry
        self._save_cache()
        return entry
