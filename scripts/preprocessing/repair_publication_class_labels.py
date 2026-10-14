#!/usr/bin/env python3
"""Repair class labels in an existing publication bundle WITHOUT touching frames.csv.

Recover MINDS-Libras labels directly from source_video_name and validate signer
and class codes. Restore the official INCLUDE-50 vocabulary from the small,
verified include50_official_class_inventory.csv created by its extraction notebook.
Refuse ambiguous or incompatible metadata. Never invent UFOP/KSL labels.

Commands:
  python scripts/preprocessing/repair_publication_class_labels.py \
    --bundle data/processed/multilingual-islr-mediapipe-dissertation --dry-run
  python scripts/preprocessing/repair_publication_class_labels.py \
    --bundle data/processed/multilingual-islr-mediapipe-dissertation
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

MINDS_FILENAME = re.compile(r"^(\d{2})(.+?)Sinalizador(\d+)(?:-\d+)?\.mp4$", re.I)
META_FILES = ("classes.csv", "samples.csv", "data_dictionary.csv", "README.md", "manifest.json", "SHA256SUMS")
LABEL_DESCRIPTION = (
    "INCLUDE-50 official benchmark label from official_sign; KSL sign text; "
    "MINDS-Libras Portuguese name parsed from the original video filename; "
    "empty for UFOP pending an independently verified label mapping. "
    "No cross-language label harmonization is implied."
)
SOURCE_ID_DESCRIPTION = (
    "Class ID in the extracted source CSV. INCLUDE-50 0-49 IDs were assigned "
    "by the extraction notebook, not necessarily by the original class folders."
)
SOURCE_KEY_DESCRIPTION = (
    "INCLUDE-50 extraction class_key (category::raw sign name), or UFOP sign_key. "
    "An extraction-derived key is not necessarily an original corpus identifier."
)


def read_table(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Bad or repeated CSV headers: {path}")
        rows = list(reader)
    for i, row in enumerate(rows, 2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed CSV row in {path}:{i}")
    return list(reader.fieldnames), rows


def save_table(path: Path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest_file(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_sums(path: Path):
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        if not match:
            raise ValueError(f"Invalid SHA256SUMS entry: {line!r}")
        check_hash, file_name = match.groups()
        if file_name in found or '/' in file_name or '\\' in file_name:
            raise ValueError(f"Duplicate or unsafe checksum entry: {file_name}")
        found[file_name] = check_hash
    required = {"frames.csv", "classes.csv", "samples.csv", "data_dictionary.csv", "README.md", "manifest.json"}
    if not required.issubset(found):
        raise ValueError(f"Missing checksum entries: {required - found.keys()}")
    return found


def prepare(bundle: Path, inventory: Path, expected_minds: int, expected_include: int,
            expected_minds_classes: int, expected_include_classes: int):
    for name in META_FILES + ("frames.csv",):
        if not (bundle / name).is_file():
            raise FileNotFoundError(bundle / name)
    if not inventory.is_file():
        raise FileNotFoundError(f"Official INCLUDE-50 class inventory required: {inventory}")
    sums = parse_sums(bundle / "SHA256SUMS")
    for name in ("classes.csv", "samples.csv", "data_dictionary.csv", "manifest.json", "README.md"):
        if digest_file(bundle / name) != sums[name]:
            raise ValueError(f"Checksum already differs: {name}. Investigate before modifying.")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete_export") is not True:
        raise ValueError("Bundle is not a complete export.")
    class_header, classes = read_table(bundle / "classes.csv")
    sample_header, samples = read_table(bundle / "samples.csv")
    _, raw_inventory = read_table(inventory)
    dictionary_header, dictionary = read_table(bundle / "data_dictionary.csv")
    required_class_columns = {"class_id", "source_class_id", "label", "category_name", "source_class_key"}
    required_sample_columns = {"sample_id", "source_video_name", "source_signer_id"}
    required_inventory_columns = {"sign_id", "official_sign", "sign", "class_key", "category"}
    if not required_class_columns.issubset(class_header) or not required_sample_columns.issubset(sample_header):
        raise ValueError("Bundle's classes.csv or samples.csv schema is incompatible.")
    if not required_inventory_columns.issubset(raw_inventory[0] if raw_inventory else []):
        raise ValueError("Official inventory lacks required columns.")
    classes_by_id = {}
    for row in classes:
        key = row["class_id"]
        if key in classes_by_id:
            raise ValueError(f"Duplicate class_id: {key}")
        classes_by_id[key] = row
    minds_seen, label_variants = set(), defaultdict(set)
    for row in samples:
        if not row["sample_id"].startswith("minds::"):
            continue
        if row["sample_id"] in minds_seen:
            raise ValueError(f"Duplicate MINDS sample_id: {row['sample_id']}")
        minds_seen.add(row["sample_id"])
        match = MINDS_FILENAME.fullmatch(row["source_video_name"])
        if not match:
            raise ValueError(f"Unexpected MINDS filename: {row['source_video_name']!r}")
        code, name, signer = match.groups()
        if not name.strip() or not row["source_signer_id"].isascii() or not row["source_signer_id"].isdecimal():
            raise ValueError(f"Invalid MINDS sample metadata: {row!r}")
        if int(signer) != int(row["source_signer_id"]):
            raise ValueError(f"Signer differs from filename: {row['source_video_name']!r}")
        expected_sample_id = f"minds::{quote(row['source_signer_id'], safe='')}::{quote(row['source_video_name'], safe='')}"
        if row["sample_id"] != expected_sample_id:
            raise ValueError(f"MINDS sample_id does not match signer/filename: {row['sample_id']}")
        key = f"minds::{code}"
        if key not in classes_by_id:
            raise ValueError(f"Unknown MINDS class {key}: {row['source_video_name']}")
        label_variants[key].add(name)
    if len(minds_seen) != expected_minds or len(label_variants) != expected_minds_classes:
        raise ValueError(f"MINDS: {len(minds_seen)} samples/{len(label_variants)} classes; expected {expected_minds}/{expected_minds_classes}.")
    conflicts = {c: v for c, v in label_variants.items() if len(v) != 1}
    if conflicts:
        raise ValueError(f"Conflicting MINDS labels: {conflicts}")
    official_labels = {}
    for row in raw_inventory:
        if not row["sign_id"].isascii() or not row["sign_id"].isdecimal():
            raise ValueError(f"Invalid INCLUDE-50 sign_id {row['sign_id']!r}")
        key = f"include50::{int(row['sign_id'])}"
        if key in official_labels:
            raise ValueError(f"Repeated inventory sign_id: {key}")
        if not row["official_sign"].strip() or not row["sign"].strip():
            raise ValueError(f"Empty INCLUDE-50 sign label for {key}")
        actual = classes_by_id.get(key)
        if actual is None:
            raise ValueError(f"Inventory class absent from publication: {key}")
        if (actual["source_class_key"] != row["class_key"]
            or actual["category_name"] != row["category"]):
            raise ValueError(f"INCLUDE-50 source key/category differs from inventory for {key}")
        if actual["label"] not in {row["sign"], row["official_sign"]}:
            raise ValueError(f"Unrecognized INCLUDE-50 label for {key}: {actual['label']!r}")
        official_labels[key] = row["official_sign"]
    include_samples = [s for s in samples if s["sample_id"].startswith("include50::")]
    if len(include_samples) != expected_include or len(official_labels) != expected_include_classes:
        raise ValueError(f"INCLUDE-50: {len(include_samples)} samples/{len(official_labels)} classes; expected {expected_include}/{expected_include_classes}")
    for sample in include_samples:
        source_sequence = sample.get("source_sequence_id", "")
        if not source_sequence or sample["sample_id"] != f"include50::{quote(source_sequence, safe='')}":
            raise ValueError(f"INCLUDE-50 sample ID/sequence mismatch: {sample['sample_id']}")
    published_minds = {key for key in classes_by_id if key.startswith("minds::")}
    published_include = {key for key in classes_by_id if key.startswith("include50::")}
    if published_minds != set(label_variants) or published_include != set(official_labels):
        raise ValueError("Classes from samples/inventory do not match all publication class IDs.")
    if len({s["sample_id"] for s in include_samples}) != len(include_samples):
        raise ValueError("Duplicate INCLUDE-50 sample IDs.")
    differences = []
    for row in classes:
        desired = None
        if row["class_id"] in label_variants:
            desired = next(iter(label_variants[row["class_id"]]))
        elif row["class_id"] in official_labels:
            desired = official_labels[row["class_id"]]
        if desired is not None and row["label"] != desired:
            differences.append((row["class_id"], row["label"], desired))
            row["label"] = desired
    dictionary_fields = {
        "label": LABEL_DESCRIPTION,
        "source_class_id": SOURCE_ID_DESCRIPTION,
        "source_class_key": SOURCE_KEY_DESCRIPTION,
    }
    existing = set()
    for row in dictionary:
        if row.get("table") == "classes.csv" and row.get("column") in dictionary_fields:
            row["description"] = dictionary_fields[row["column"]]
            existing.add(row["column"])
    if existing != set(dictionary_fields):
        raise ValueError(f"Missing data-dictionary records: {set(dictionary_fields) - existing}")
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    appendix = """\n### Class label provenance\n\n- **INCLUDE-50:** `label` uses the official benchmark name (`official_sign`); `source_class_key` retains the extraction-derived category/raw-name key. The 0–49 numeric IDs follow the reference extraction's class ordering.\n- **KSL:** `label` preserves the source sign mapping without translation or spelling modernization.\n- **MINDS-Libras:** `label` is the original Portuguese sign text embedded in the video filename; the class code and signer code are cross-checked.\n- **LIBRAS-UFOP:** `label` is empty because no independently verified source ID-to-name mapping has been supplied.\n\nNo source-local label is merged or translated across sign languages.\n"""
    if "### Class label provenance" in readme:
        readme = readme.split("### Class label provenance", 1)[0].rstrip() + "\n" + appendix
    else:
        readme = readme.rstrip() + "\n" + appendix
    manifest["metadata_label_policy"] = "MINDS original filename; INCLUDE-50 official inventory; KSL unchanged; UFOP unknown"
    manifest["metadata_corrected_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["metadata_include50_inventory_sha256"] = digest_file(inventory)
    return (class_header, classes, dictionary_header, dictionary, readme, manifest, differences, sums,
            {"minds_samples": len(minds_seen), "include_samples": len(include_samples),
             "minds_classes": len(label_variants), "include_classes": len(official_labels)})


def apply(bundle: Path, prepared, dry_run: bool):
    (class_header, classes, dictionary_header, dictionary, readme, manifest, differences, sums, counts) = prepared
    print("Verified:", counts)
    print("Label modifications:", len(differences))
    for key, old, new in differences:
        print(f"  {key}: {old!r} => {new!r}")
    if dry_run:
        print("DRY RUN: no files were changed.")
        return
    backup = bundle.parent / ("." + bundle.name + "-metadata-backup-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    backup.mkdir(parents=False, exist_ok=False)
    changed_names = ("classes.csv", "data_dictionary.csv", "README.md", "manifest.json", "SHA256SUMS")
    for name in changed_names:
        shutil.copy2(bundle / name, backup / name)
    # Prepare all small new files in the bundle's filesystem, then atomically replace.
    with tempfile.TemporaryDirectory(prefix=".metadata-stage-", dir=bundle.parent) as staging_name:
        staging = Path(staging_name)
        save_table(staging / "classes.csv", class_header, classes)
        save_table(staging / "data_dictionary.csv", dictionary_header, dictionary)
        (staging / "README.md").write_text(readme, encoding="utf-8")
        (staging / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for name in changed_names[:-1]:
            sums[name] = digest_file(staging / name)
        (staging / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name, digest in sums.items()), encoding="utf-8")
        try:
            for name in changed_names:
                os.replace(staging / name, bundle / name)
        except OSError:
            # Restore every small file if a replacement fails mid-operation.
            for name in changed_names:
                shutil.copy2(backup / name, bundle / name)
            raise
    print("UPDATED class labels and documentation. Backup outside bundle:", backup)
    print("frames.csv untouched; samples.csv read for verification but not modified.")
    print("Run audit and verify hashes before uploading.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--inventory", type=Path,
                        default=Path("data/interim/include50_official/include50_official_class_inventory.csv"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--expected-minds-samples", type=int, default=1158)
    parser.add_argument("--expected-include-samples", type=int, default=958)
    parser.add_argument("--expected-minds-classes", type=int, default=20)
    parser.add_argument("--expected-include-classes", type=int, default=50)
    args = parser.parse_args()
    prepared = prepare(args.bundle, args.inventory, args.expected_minds_samples,
                       args.expected_include_samples, args.expected_minds_classes, args.expected_include_classes)
    apply(args.bundle, prepared, args.dry_run)


if __name__ == "__main__":
    main()
