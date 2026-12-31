"""SW-R10A: derive the corrected-v2 tokenizer release from the historical merges.

Reads the historical production tokenizer (experiments/tokenizer, legacy-boundary-v1,
never modified), writes a corrected-v2 copy with identical vocabulary and merges to
experiments/tokenizer-corrected-v2, and records both complete identities.
Output: experiments/sw-r10/tokenizer-identities.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from foundation.tokenizer import TokenizerV2  # noqa: E402
from foundation.tokenizer.identity import compute_identity  # noqa: E402
from foundation.tokenizer.tokenizer import ENCODING_CORRECTED_V2  # noqa: E402

HIST = ROOT / "experiments" / "tokenizer"
CORRECTED = ROOT / "experiments" / "tokenizer-corrected-v2"
OUT = ROOT / "experiments" / "sw-r10" / "tokenizer-identities.json"


def main() -> int:
    legacy = TokenizerV2.load(HIST)
    corrected = TokenizerV2(merges=legacy.merges, special_tokens=legacy.special_tokens,
                            version=legacy.version, encoding=ENCODING_CORRECTED_V2)
    if not CORRECTED.exists():
        corrected.save(CORRECTED)
    reloaded = TokenizerV2.load(CORRECTED)
    legacy_id = compute_identity(legacy).to_dict()
    corrected_id = compute_identity(reloaded).to_dict()
    report = {
        "schema": "sw10-tokenizer-identities-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "historical_dir": str(HIST.relative_to(ROOT)),
        "corrected_dir": str(CORRECTED.relative_to(ROOT)),
        "legacy_boundary_v1": legacy_id,
        "corrected_v2": corrected_id,
        "same_vocabulary": legacy_id["vocab_digest"] == corrected_id["vocab_digest"],
        "same_merges": legacy_id["merges_digest"] == corrected_id["merges_digest"],
        "behaviour_differs": legacy_id["behaviour_digest"] != corrected_id["behaviour_digest"],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("same_vocabulary", "same_merges", "behaviour_differs")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
