"""
ForexGuard: Export Layer.

Exports generated data to:
  1. events_unlabeled.parquet: model training (no labels)
  2. label_key.parquet: offline evaluation
  3. events_stream.jsonl: streaming replay (no labels)
  4. user_metadata.csv: audit trail
  5. run_manifest.json: reproducibility manifest
"""

import os
import json
import hashlib
from datetime import datetime

import pandas as pd

from .config import (
    OUTPUT_DIR,
    EVENTS_PARQUET,
    LABEL_KEY_PARQUET,
    EVENTS_JSONL,
    USER_METADATA_CSV,
    RUN_MANIFEST_JSON,
    SEED,
    NUM_USERS,
    SIM_DAYS,
)
from .schemas import Event, LabelEntry, UserAgent


def export_all(
    events: list[Event],
    labels: list[LabelEntry],
    users: list[UserAgent],
    output_dir: str = None,
):
    """Export all artifacts."""
    out = output_dir or OUTPUT_DIR
    os.makedirs(out, exist_ok=True)

    print(
        f" Exporting {len(events)} events, {len(labels)} labels, {len(users)} users..."
    )

    events_path = export_events_parquet(events, out)
    labels_path = export_label_key(labels, out)
    jsonl_path = export_events_jsonl(events, out)
    metadata_path = export_user_metadata(users, out)
    manifest_path = export_manifest(
        events_path, labels_path, jsonl_path, metadata_path, out
    )

    print(" Export complete:")
    print(f"   Events:   {events_path}")
    print(f"   Labels:   {labels_path}")
    print(f"   Stream:   {jsonl_path}")
    print(f"   Users:    {metadata_path}")
    print(f"   Manifest: {manifest_path}")


def export_events_parquet(events: list[Event], output_dir: str) -> str:
    """Export events to parquet (no labels)."""
    records = [e.to_dict() for e in events]
    df = pd.DataFrame(records)

    # Ensure proper types
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    path = os.path.join(output_dir, EVENTS_PARQUET)
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def export_label_key(labels: list[LabelEntry], output_dir: str) -> str:
    """Export label key to parquet."""
    records = [lbl.to_dict() for lbl in labels]
    df = pd.DataFrame(records)

    path = os.path.join(output_dir, LABEL_KEY_PARQUET)
    df.to_parquet(path, index=False, engine="pyarrow")
    return path


def export_events_jsonl(events: list[Event], output_dir: str) -> str:
    """Export events as JSONL for streaming replay (no labels)."""
    path = os.path.join(output_dir, EVENTS_JSONL)
    with open(path, "w") as f:
        for event in events:
            line = json.dumps(event.to_stream_dict(), default=str)
            f.write(line + "\n")
    return path


def export_user_metadata(users: list[UserAgent], output_dir: str) -> str:
    """Export flat user metadata CSV."""
    records = [u.metadata_dict() for u in users]
    df = pd.DataFrame(records)

    path = os.path.join(output_dir, USER_METADATA_CSV)
    df.to_csv(path, index=False)
    return path


def export_manifest(
    events_path: str,
    labels_path: str,
    jsonl_path: str,
    metadata_path: str,
    output_dir: str,
) -> str:
    """Export run manifest for reproducibility."""
    manifest = {
        "seed": SEED,
        "num_users": NUM_USERS,
        "sim_days": SIM_DAYS,
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "artifacts": {
            "events_parquet": {
                "path": events_path,
                "sha256": _file_hash(events_path),
            },
            "label_key": {
                "path": labels_path,
                "sha256": _file_hash(labels_path),
            },
            "events_jsonl": {
                "path": jsonl_path,
                "sha256": _file_hash(jsonl_path),
            },
            "user_metadata": {
                "path": metadata_path,
                "sha256": _file_hash(metadata_path),
            },
        },
    }

    path = os.path.join(output_dir, RUN_MANIFEST_JSON)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    return path


def _file_hash(filepath: str) -> str:
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()
