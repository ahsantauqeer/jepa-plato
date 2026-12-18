"""Print the encoder registry (the appendix preprocessing table).

    python scripts/list_encoders.py            # plain table
    python scripts/list_encoders.py --markdown # paste into the paper appendix
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from encoders.registry import SPECS  # noqa: E402

cols = ["name", "modality", "family", "model_id", "layer", "pooling", "params_m", "extra", "notes"]
df = pd.DataFrame([s.as_row() for s in SPECS])[cols]
if "--markdown" in sys.argv:
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for _, r in df.iterrows():
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
else:
    with pd.option_context("display.max_colwidth", 48, "display.width", 200):
        print(df.drop(columns=["notes"]).to_string(index=False))
