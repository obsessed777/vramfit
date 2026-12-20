"""Fetch top trending open-weight text-generation models from Hugging Face into trending_catalog.json."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from vramfit.catalog import OPEN_MODEL_CATALOG
from vramfit.hf_client import ModelConfigError, load_model_spec

HF_API_URL = (
    "https://huggingface.co/api/models"
    "?pipeline_tag=text-generation&sort=likes&direction=-1&limit=40"
)
OUTPUT_FILE = Path(__file__).resolve().parents[1] / "src" / "vramfit" / "trending_catalog.json"

ALLOWED_FAMILIES = ("qwen", "llama", "deepseek", "gemma", "mistral", "phi", "granite", "smollm")


def _infer_family(model_id: str) -> str:
    low = model_id.lower()
    for fam in ALLOWED_FAMILIES:
        if fam in low:
            return fam
    return "community"


def main() -> None:
    req = Request(HF_API_URL, headers={"User-Agent": "vramfit-sync/0.2.0"})
    with urlopen(req, timeout=20) as resp:
        items = json.loads(resp.read().decode("utf-8"))

    existing_ids = {m.spec.model_id.lower() for m in OPEN_MODEL_CATALOG}
    discovered: list[dict] = []

    for item in items:
        model_id = str(item.get("id", "")).strip()
        if not model_id or model_id.lower() in existing_ids:
            continue
        if item.get("gated") or item.get("private"):
            continue
        try:
            spec = load_model_spec(model_id, use_cache=False)
        except (ModelConfigError, ValueError):
            continue
        # Skip tiny toy models (<0.5B) or broken configs
        if spec.total_params_b < 0.5 or spec.total_params_b > 1000:
            continue

        short_name = model_id.split("/")[-1][:24]
        discovered.append(
            {
                "spec": asdict(spec),
                "family": _infer_family(model_id),
                "display_name": short_name,
                "quality_score": min(92.0, 58.0 + min(34.0, spec.total_params_b * 0.9)),
                "tasks": ["general", "chat"],
                "ollama_tag": "",
            }
        )
        if len(discovered) >= 15:
            break

    OUTPUT_FILE.write_text(json.dumps(discovered, indent=2), encoding="utf-8")
    print(f"Synced {len(discovered)} trending HF models to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
