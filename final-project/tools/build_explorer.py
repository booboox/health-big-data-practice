"""Rebuild a single offline HTML calculator from the saved external predictions."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / "results/external_clean.csv").open(encoding="utf-8", newline="") as stream:
        rows = [
            [int(r["y"]), int(r["nX"]) > 0, float(r["LR"]), float(r["RF"]),
             int(r["LR_rank"]), int(r["RF_rank"])]
            for r in csv.DictReader(stream)
        ]
    assert len(rows) == 647 and sum(r[0] for r in rows) == 185
    assert sum(r[1] for r in rows) == 205 and sum(r[1] * r[0] for r in rows) == 17
    for index in (4, 5):
        assert sorted(r[index] for r in rows) == list(range(1, len(rows) + 1))
    template = Path(__file__).with_name("explorer.html.in").read_text(encoding="utf-8")
    assert template.count("__SCORES__") == 1
    data = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    out = ROOT / "docs/复核工具.html"
    out.write_text(template.replace("__SCORES__", data), encoding="utf-8")
    print(f"Built {out.name} from {len(rows)} saved predictions.")


if __name__ == "__main__":
    main()
