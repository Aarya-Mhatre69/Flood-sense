"""Write contracts/floodresult-1.schema.json from app.api.floodresult (run after changing the models)."""
import json
from pathlib import Path

from app.api.floodresult import json_schema

OUT = Path(__file__).resolve().parents[1] / "contracts" / "floodresult-1.schema.json"

if __name__ == "__main__":
    OUT.write_text(json.dumps(json_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
