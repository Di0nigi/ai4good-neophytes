#!/usr/bin/env python3
'Build a separate full-tile, mixed-species evaluation set for grouped CV5.'
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio

BASELINE_ROOT = Path(
    "/zfs/ai4good/groups/neophytes/mkorch/plantnet-experiment/results/"
    "segformer_mitb2_grouped_cv5_20261208"
)
DATA_ROOT = Path("/zfs/ai4good/datasets/Neophytes")
FOLDS = {
    "cv1": ["Arlesheim_1", "Dietikon_1", "Basel_3", "Aarau_1"],
    "cv2": ["Aarau_3", "Olten_1", "Aarau_2", "Ardon_3"],
    "cv3": ["Dornach_1", "Rivera_1", "Basel_2", "Waltenschwil_1"],
    "cv4": ["Sion_1", "Rivera_2", "Dornach_2", "Ardon_1"],
    "cv5": ["Chamoson_1", "Ardon_2", "Basel_4", "Rueti_1"],
}
CLASS_NAMES = [
    "other_background", "B_davidii", "R_typhina", "R_japonica",
    "B_orientalis", "S_inaequidens", "A_altissima",
]
IMAGE_SIZE = 2048


def digest_order(seed: int, path: Path) -> bytes:
    """Stable pseudo-random order independent of Python's hash randomization."""
    return hashlib.sha256(f"{seed}\t{path}".encode()).digest()


def broad_site(subsite_name: str) -> str:
    """Turn names such as Basel_3_1 into their CV grouping Basel_3."""
    return re.sub(r"_\d+$", "", subsite_name)


def read_manifest_paths(path: Path) -> set[str]:
    with path.open(newline="") as stream:
        return {str(Path(row["image_path"])) for row in csv.DictReader(stream)}


def manifest_tile_pairs() -> list[dict[str, str]]:
    """Use verified image-mask pairs already present in the grouped CV manifests."""
    pairs: dict[str, dict[str, str]] = {}
    for source_fold in FOLDS:
        for manifest_name in ("train_manifest.csv", "validation_manifest.csv", "test_manifest.csv"):
            path = BASELINE_ROOT / source_fold / manifest_name
            with path.open(newline="") as stream:
                for row in csv.DictReader(stream):
                    image = str(Path(row["image_path"]))
                    current = pairs.get(image)
                    if current and current["mask_path"] != row["mask_path"]:
                        raise RuntimeError(f"Conflicting masks listed for {image}")
                    pairs[image] = {
                        "image_path": image,
                        "mask_path": row["mask_path"],
                        "site_split": row["site_split"],
                    }
    return list(pairs.values())


def raw_site_tile_pairs(sites: set[str], verified_pairs: list[dict[str, str]]) -> list[dict[str, str]]:
    """Add unambiguous source-image/mask pairs found in the original site folders.

    A pair is accepted by a shared date, subsite, and final grid-coordinate key.
    If multiple images or masks share a key, the pair is skipped unless the
    saved CV manifests already provide a verified mapping for that image.
    """
    verified = {row["image_path"]: row for row in verified_pairs}
    result = dict(verified)

    def key_for(path: Path, subsite: str):
        match = re.search(r"_(\d+)_(\d+)$", path.stem)
        marker = f"_{subsite}_"
        if not match or marker not in path.stem:
            return None
        date_prefix = path.stem.split(marker, 1)[0]
        return date_prefix, subsite, match.group(1), match.group(2)

    for year_dir in DATA_ROOT.iterdir():
        if not year_dir.is_dir():
            continue
        for site in sites:
            for subsite_dir in year_dir.glob(f"{site}_*"):
                if not subsite_dir.is_dir() or broad_site(subsite_dir.name) != site:
                    continue
                subsite = subsite_dir.name
                for partition in ("train", "val", "test"):
                    part_dir = subsite_dir / partition
                    image_dir, mask_dir = part_dir / "images", part_dir / "masks_prep"
                    image_by_key: dict[tuple[str, str, str, str], list[Path]] = defaultdict(list)
                    mask_by_key: dict[tuple[str, str, str, str], list[Path]] = defaultdict(list)
                    for image in image_dir.glob("*.tif"):
                        key = key_for(image, subsite)
                        if key is not None:
                            image_by_key[key].append(image.resolve())
                    for mask in mask_dir.glob("*.tif"):
                        key = key_for(mask, subsite)
                        if key is not None:
                            mask_by_key[key].append(mask.resolve())
                    for key in image_by_key.keys() & mask_by_key.keys():
                        images, masks = image_by_key[key], mask_by_key[key]
                        for image in images:
                            image_key = str(image)
                            known = verified.get(image_key)
                            if known and Path(known["mask_path"]).resolve() in masks:
                                result[image_key] = known
                        if len(images) == 1 and len(masks) == 1:
                            image_key, mask_key = str(images[0]), str(masks[0])
                            result.setdefault(image_key, {
                                "image_path": image_key,
                                "mask_path": mask_key,
                                "site_split": str(Path(year_dir.name) / subsite / partition),
                            })
    return list(result.values())


def select_fold_source_tiles(
    fold: str,
    seed: int,
    cap: int,
    verified_pairs: list[dict[str, str]],
    all_pairs: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Select a stable, subsite-stratified source pool from verified manifests."""
    heldout = set(FOLDS[fold])
    same_fold_forbidden = set()
    for name in ("train_manifest.csv", "validation_manifest.csv", "test_manifest.csv"):
        same_fold_forbidden |= read_manifest_paths(BASELINE_ROOT / fold / name)
    known_images = {row["image_path"] for row in verified_pairs}
    selected: dict[str, dict[str, str]] = {}
    raw_by_subsite: dict[str, list[dict[str, str]]] = {}
    for row in verified_pairs:
        subsite = Path(row["site_split"]).parts[-2]
        site = broad_site(subsite)
        if site not in heldout:
            continue
        image = row["image_path"]
        if image in same_fold_forbidden:
            continue
        selected[image] = row
    for row in all_pairs:
        image = row["image_path"]
        if image in known_images or image in same_fold_forbidden:
            continue
        subsite = Path(row["site_split"]).parts[-2]
        if broad_site(subsite) in heldout:
            raw_by_subsite.setdefault(subsite, []).append(row)
    for subsite, rows in raw_by_subsite.items():
        unique = {row["image_path"]: row for row in rows}
        ordered = sorted(unique.values(), key=lambda row: digest_order(seed, Path(row["image_path"])))
        for row in ordered[:cap]:
            selected[row["image_path"]] = row
    return list(selected.values())


def tile_mask_summary(mask_path: Path, min_pixels: int, min_valid: float):
    """Return dimensions, valid fraction, and class pixel counts, or None."""
    with rasterio.open(mask_path) as src:
        if (src.height, src.width) != (IMAGE_SIZE, IMAGE_SIZE):
            return None
        mask = src.read(1)
    valid = (mask >= 0) & (mask <= 6)
    valid_fraction = float(valid.mean())
    if valid_fraction < min_valid:
        return None
    counts = np.bincount(mask[valid].astype(np.int64), minlength=7)[:7]
    foreground = [int(i) for i in range(1, 7) if counts[i] >= min_pixels]
    return valid_fraction, counts.tolist(), foreground


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument(
        "--tiles-per-subsite", type=int, default=200,
        help="Maximum source tiles to inspect from each held-out subsite.",
    )
    parser.add_argument("--min-species-pixels", type=int, default=1000)
    parser.add_argument("--min-valid-fraction", type=float, default=0.98)
    args = parser.parse_args()
    if args.tiles_per_subsite < 1 or args.min_species_pixels < 1:
        raise SystemExit("tiles-per-subsite and min-species-pixels must be positive")
    if not 0 < args.min_valid_fraction <= 1:
        raise SystemExit("min-valid-fraction must be in (0, 1]")

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    verified_pairs = manifest_tile_pairs()
    all_sites = {site for fold_sites in FOLDS.values() for site in fold_sites}
    all_pairs = raw_site_tile_pairs(all_sites, verified_pairs)
    fold_summaries = {}
    for fold, heldout_sites in FOLDS.items():
        fold_source = BASELINE_ROOT / fold
        train_paths = read_manifest_paths(fold_source / "train_manifest.csv")
        val_paths = read_manifest_paths(fold_source / "validation_manifest.csv")
        prior_test_paths = read_manifest_paths(fold_source / "test_manifest.csv")
        rows = []
        audit = Counter()
        candidates = select_fold_source_tiles(
            fold, args.seed, args.tiles_per_subsite, verified_pairs, all_pairs
        )
        audit["sampled_tiles"] = len(candidates)
        for candidate in candidates:
            image_path = Path(candidate["image_path"])
            image_key = str(image_path)
            if image_key in train_paths or image_key in val_paths:
                raise RuntimeError(f"Held-out candidate overlaps train/validation: {image_key}")
            if image_key in prior_test_paths:
                audit["excluded_prior_crop_test_tiles"] += 1
                continue
            mask_path = Path(candidate["mask_path"])
            with rasterio.open(image_path) as src:
                if (src.height, src.width) != (IMAGE_SIZE, IMAGE_SIZE) or src.count < 3:
                    audit["not_2048_rgb"] += 1
                    continue
                image_transform, image_crs = src.transform, src.crs
            with rasterio.open(mask_path) as mask_src:
                if (mask_src.height, mask_src.width) != (IMAGE_SIZE, IMAGE_SIZE):
                    audit["mask_not_2048"] += 1
                    continue
                if mask_src.crs != image_crs or not mask_src.transform.almost_equals(image_transform):
                    audit["image_mask_georeference_mismatch"] += 1
                    continue
            summary = tile_mask_summary(
                mask_path, args.min_species_pixels, args.min_valid_fraction
            )
            if summary is None:
                audit["not_fully_annotated_2048"] += 1
                continue
            valid_fraction, class_counts, foreground = summary
            if len(foreground) < 2:
                audit["single_species_or_background_tile"] += 1
                continue
            audit["mixed_tiles"] += 1
            subsite = Path(candidate["site_split"]).parts[-2]
            rows.append({
                "fold": fold,
                "site": broad_site(subsite),
                "subsite": subsite,
                "source_partition": image_path.parent.parent.name,
                "image_path": image_key,
                "mask_path": str(mask_path.resolve()),
                "width": IMAGE_SIZE,
                "height": IMAGE_SIZE,
                "valid_fraction": f"{valid_fraction:.8f}",
                "species_ids_present": ";".join(map(str, foreground)),
                "species_names_present": ";".join(CLASS_NAMES[i] for i in foreground),
                "class_pixel_counts": ";".join(map(str, class_counts)),
                "selection_seed": args.seed,
            })

        rows.sort(key=lambda row: (row["site"], digest_order(args.seed, Path(row["image_path"]))))
        fold_dir = out / fold
        fold_dir.mkdir()
        fields = list(rows[0].keys()) if rows else [
            "fold", "site", "subsite", "source_partition", "image_path", "mask_path",
            "width", "height", "valid_fraction", "species_ids_present",
            "species_names_present", "class_pixel_counts", "selection_seed",
        ]
        with (fold_dir / "mixed_tiles.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        fold_summaries[fold] = {"heldout_sites": heldout_sites, "audit_counts": dict(audit),
                                "selected_tiles": len(rows)}
        print(f"{fold}: sampled {audit['sampled_tiles']} tiles; selected {len(rows)} mixed tiles; "
              f"audit={dict(audit)}", flush=True)

    protocol = {
        "purpose": "Separate full-tile mixed-species evaluation; not used for training or model selection.",
        "folds": FOLDS,
        "image_size": IMAGE_SIZE,
        "selection": {
            "deterministic_seed": args.seed,
            "source_pool": "verified CV-manifest pairs plus unambiguous date/subsite/grid-coordinate pairs from raw held-out-site folders",
            "max_source_tiles_per_subsite": args.tiles_per_subsite,
            "exclude_source_tiles_in_original_crop_test": True,
            "require_valid_mask_fraction_at_least": args.min_valid_fraction,
            "require_at_least_two_foreground_species_each_with_pixels_at_least": args.min_species_pixels,
            "allowed_mask_ids": list(range(7)),
        },
        "split_rule": "Only source tiles from the corresponding CV fold's held-out sites; train/validation source paths checked.",
        "inference_plan": "Evaluate the complete 2048x2048 tile using sixteen non-overlapping 512x512 score regions with 1024x1024 context inputs.",
        "fold_summaries": fold_summaries,
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
