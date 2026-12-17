"""Read-only data loader for CSV requests, campaign briefs, and SQLite tables."""

from __future__ import annotations

import csv
import glob
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


class DatasetLoader:
    """Loads marketing requests, campaign briefs, and SQLite evidence tables."""

    def __init__(self, dataset_dir: Optional[Path] = None) -> None:
        self.dataset_dir = Path(dataset_dir) if dataset_dir else DEFAULT_DATASET_DIR
        self._brief_map: Optional[Dict[str, Dict[str, str]]] = None

    def load_requests(self, filename: str = "marketing_requests.csv") -> List[Dict[str, str]]:
        path = self.dataset_dir / filename
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def load_sample_requests(self) -> List[Dict[str, str]]:
        return self.load_requests("sample_marketing_requests.csv")

    def load_sample_outputs(self) -> List[Dict[str, str]]:
        return self.load_requests("sample_output.csv")

    def get_campaign_brief(self, campaign_id: str) -> Optional[Dict[str, str]]:
        if self._brief_map is None:
            self._brief_map = {}
            brief_dir = self.dataset_dir / "campaign_briefs"
            for p in sorted(brief_dir.glob("*.md")):
                text = p.read_text(encoding="utf-8")
                cid = self._extract_campaign_id(text)
                if cid:
                    self._brief_map[cid] = {
                        "campaign_id": cid,
                        "filename": p.name,
                        "path": str(p),
                        "content": text,
                    }
        return self._brief_map.get(campaign_id)

    @staticmethod
    def _extract_campaign_id(text: str) -> Optional[str]:
        for line in text.splitlines():
            if "Campaign ID" in line and "`" in line:
                parts = line.split("`")
                if len(parts) >= 2:
                    return parts[1].strip()
        return None

    def query_sqlite(
        self,
        db_name: str,
        sql: str,
        params: tuple[Any, ...] = (),
    ) -> List[Dict[str, Any]]:
        db_path = self.dataset_dir / db_name
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
