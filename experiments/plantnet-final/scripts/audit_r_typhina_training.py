#!/usr/bin/env python3
'Summarize fixed training manifests and make RGB/annotation examples.'

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment")
RESULTS = ROOT / "results/plantnet_grouped_cv5_20261123"
BASELINE = "finetune_weighted_sqrt_seed43_strictsplit"
FOLDS = {
    "cv1": ("Arlesheim_1", "Dietikon_1", "Basel_3", "Aarau_1"),
    "cv2": ("Aarau_3", "Olten_1", "Aarau_2", "Ardon_3"),
    "cv3": ("Dornach_1", "Rivera_1", "Basel_2", "Waltenschwil_1"),
    "cv4": ("Sion_1", "Rivera_2", "Dornach_2", "Ardon_1"),
    "cv5": ("Chamoson_1", "Ardon_2", "Basel_4", "Rueti_1"),
}
CLASS_NAMES = {
    2: "R. typhina",
    6: "A. altissima",
}
COLORS = {2: (200, 119, 65), 6: (180, 76, 211)}

sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_pretrained_vitb as ev  # noqa: E402


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def site_group(path: str) -> str:
    plot = Path(path).parent.name
    for fold_sites in FOLDS.values():
        for site in fold_sites:
            if plot == site or plot.startswith(site + "_"):
                return site
    return plot


def choose_examples(candidates: list[dict[str, str]], limit: int = 8) -> list[dict[str, str]]:
    """Choose one crop per source tile while spreading picks over site groups."""
    by_site: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_tiles = set()
    for row in candidates:
        key = row["image_path"]
        if key in seen_tiles:
            continue
        seen_tiles.add(key)
        by_site[site_group(row["site_split"])].append(row)
    rng = random.Random(143)
    for site_rows in by_site.values():
        site_rows.sort(key=lambda r: hashlib.sha256(r["image_path"].encode()).hexdigest())
        rng.shuffle(site_rows)
    picks = []
    sites = sorted(by_site)
    while len(picks) < limit:
        added = False
        for site in sites:
            if by_site[site]:
                row = by_site[site].pop()
                picks.append(row)
                added = True
                if len(picks) == limit:
                    break
        if not added:
            break
    return picks


def make_sheet(class_id: int, examples: list[dict[str, str]], output: Path) -> list[dict[str, float]]:
    cell_w, cell_h, thumb = 620, 360, 250
    cols = 2
    rows_n = max(1, (len(examples) + cols - 1) // cols)
    canvas = Image.new("RGB", (cols * cell_w, rows_n * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    title = CLASS_NAMES[class_id]
    details = []
    for i, row in enumerate(examples):
        x = (i % cols) * cell_w
        y = (i // cols) * cell_h
        y0, x0, y1, x1 = (int(row[k]) for k in ("y0", "x0", "y1", "x1"))
        rgb = ev.load_rgb_crop(Path(row["image_path"]), y0, x0, y1, x1)
        mask = ev.load_mask(Path(row["mask_path"]))[y0:y1, x0:x1]
        valid = np.isin(mask, np.arange(7))
        foreground = np.isin(mask, np.arange(1, 7))
        target_pixels = int(np.count_nonzero(mask == class_id))
        valid_pixels = int(np.count_nonzero(valid))
        foreground_pixels = int(np.count_nonzero(foreground))
        details.append({
            "target_crop_percent": 100.0 * target_pixels / max(mask.size, 1),
            "target_of_valid_foreground_percent": 100.0 * target_pixels / max(foreground_pixels, 1),
            "valid_annotation_percent": 100.0 * valid_pixels / max(mask.size, 1),
        })
        overlay = rgb.copy()
        target = mask == class_id
        tint = np.asarray(COLORS[class_id], dtype=np.float32)
        overlay[target] = (0.48 * overlay[target] + 0.52 * tint).astype(np.uint8)
        rgb_img = Image.fromarray(rgb).resize((thumb, thumb))
        overlay_img = Image.fromarray(overlay).resize((thumb, thumb))
        canvas.paste(rgb_img, (x + 28, y + 46))
        canvas.paste(overlay_img, (x + 328, y + 46))
        site = site_group(row["site_split"])
        tile = Path(row["image_path"]).name
        draw.text((x + 28, y + 10), f"{title} | {site} | target={details[-1]['target_crop_percent']:.1f}% of crop", fill="black")
        draw.text((x + 28, y + 310), "RGB", fill="black")
        draw.text((x + 328, y + 310), "RGB + target mask overlay", fill="black")
        draw.text((x + 28, y + 330), tile[:76], fill="black")
    canvas.save(output)
    return details


def main() -> None:
    out = RESULTS / "analysis_r_typhina_20261207"
    out.mkdir(parents=True, exist_ok=True)
    inventory = []
    candidates = {class_id: [] for class_id in CLASS_NAMES}
    for fold in FOLDS:
        base = RESULTS / fold / BASELINE
        split_files = {
            "train": base / "crop_manifest_train.csv",
            "validation": base / "crop_manifest_val.csv",
            "test": RESULTS / fold / "pretrained_eval/crop_manifest.csv",
        }
        for split_name, manifest in split_files.items():
            if not manifest.is_file():
                raise FileNotFoundError(manifest)
            manifest_rows = rows(manifest)
            for class_id in range(7):
                selected = [row for row in manifest_rows if int(row["target_id"]) == class_id]
                inventory.append({
                    "fold": fold,
                    "split": split_name,
                    "class_id": class_id,
                    "class_name": ev.CLASS_NAMES[class_id],
                    "crop_count": len(selected),
                    "source_tile_count": len({row["image_path"] for row in selected}),
                    "site_group_count": len({site_group(row["site_split"]) for row in selected}),
                    "site_groups": ";".join(sorted({site_group(row["site_split"]) for row in selected})),
                })
            if split_name == "train":
                for class_id in CLASS_NAMES:
                    candidates[class_id].extend(
                        {**row, "_training_fold": fold}
                        for row in manifest_rows if int(row["target_id"]) == class_id
                    )

    with (out / "fold_split_class_inventory.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(inventory[0]))
        writer.writeheader()
        writer.writerows(inventory)

    selected_summary = {}
    for class_id, name in CLASS_NAMES.items():
        examples = choose_examples(candidates[class_id])
        details = make_sheet(class_id, examples, out / f"training_examples_class_{class_id}.png")
        selected_summary[name] = [
            {
                "site_group": site_group(row["site_split"]),
                "image_path": row["image_path"],
                "mask_path": row["mask_path"],
                "crop_xyxy": [int(row[k]) for k in ("x0", "y0", "x1", "y1")],
                "training_manifest_fold": row["_training_fold"],
                "target_crop_percent": details[i]["target_crop_percent"],
                "target_of_valid_foreground_percent": details[i]["target_of_valid_foreground_percent"],
                "valid_annotation_percent": details[i]["valid_annotation_percent"],
            }
            for i, row in enumerate(examples)
        ]
    (out / "selected_training_examples.json").write_text(
        json.dumps(selected_summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"saved_to": str(out), "selected_examples": {k: len(v) for k, v in selected_summary.items()}}, indent=2))


if __name__ == "__main__":
    main()
