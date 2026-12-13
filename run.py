import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from bfsec import SIZE, Settings, iou
from generator import ReconstructedBFSEC


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
CHANNEL_SUFFIX = re.compile(r"(.+)_000([0-2])$")


def images(folder):
    if not folder.is_dir():
        raise ValueError(f"Missing folder: {folder}")
    return sorted(path for path in folder.iterdir()
                  if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def labels(folder):
    paths = {}
    for path in images(folder):
        if path.stem in paths:
            raise ValueError(f"Duplicate label ID: {path.stem}")
        paths[path.stem] = path
    return paths


def group_images(folder, label_ids=()):
    grouped = defaultdict(dict)
    for path in images(folder):
        tagged = CHANNEL_SUFFIX.fullmatch(path.stem) if path.stem not in label_ids else None
        case_id, channel = (tagged[1], int(tagged[2])) if tagged else (path.stem, 0)
        if channel in grouped[case_id]:
            raise ValueError(f"Duplicate image channel for {case_id}: {path}")
        grouped[case_id][channel] = path
    return grouped


def read(path, mode, interpolation):
    array = cv2.imread(str(path), mode)
    if array is None:
        raise ValueError(f"Could not decode {path}")
    return cv2.resize(array, (SIZE, SIZE), interpolation=interpolation)


def read_image(channels):
    if set(channels) == {0}:
        return cv2.cvtColor(read(channels[0], cv2.IMREAD_COLOR, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    if set(channels) != {0, 1, 2}:
        raise ValueError(f"Expected one RGB/grayscale file or three nnU-Net RGB channels: {channels}")
    return np.stack([read(channels[index], cv2.IMREAD_GRAYSCALE, cv2.INTER_LINEAR)
                     for index in range(3)], axis=-1)


def read_mask(path):
    mask = read(path, cv2.IMREAD_UNCHANGED, cv2.INTER_NEAREST)
    return mask > 0 if mask.ndim == 2 else (mask[..., :3] > 0).any(axis=-1)


def pick_supports(train, train_labels, shots, seed, requested):
    available = sorted(train.keys() & train_labels.keys())
    if requested:
        if len(requested) != shots or len(set(requested)) != shots:
            raise ValueError("--support-id must contain exactly --shots distinct training IDs.")
        missing = set(requested) - set(available)
        if missing:
            raise ValueError(f"Support not found in the labeled training split: {', '.join(sorted(missing))}")
        candidates = requested
    else:
        candidates = np.random.default_rng(seed).permutation(available)
    result = []
    for case_id in candidates:
        mask = read_mask(train_labels[case_id])
        if mask.any() and not mask.all():
            result.append((case_id, read_image(train[case_id]), mask))
        if len(result) == shots:
            return result
    raise ValueError(f"Expected {shots} supports with both foreground and background; found {len(result)}.")


def arguments():
    parser = argparse.ArgumentParser(description="BF-SEC few-shot inference on a 2D nnU-Net split.")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--inference-config", type=Path, default=Path(__file__).with_name("inference.json"))
    parser.add_argument("--sam2-checkpoint", required=True, type=Path)
    parser.add_argument("--dino-checkpoint", type=Path)
    parser.add_argument("--dino-repo", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shots", type=int, choices=(1, 5), default=5)
    sampling = parser.add_mutually_exclusive_group(required=True)
    sampling.add_argument("--seed", type=int)
    sampling.add_argument("--support-id", nargs="+")
    sampling.add_argument("--episodes", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    for path in (args.sam2_checkpoint, args.dino_checkpoint):
        if path is not None and not path.is_file():
            parser.error(f"Checkpoint not found: {path}")
    if args.dino_repo is not None and not (args.dino_repo / "hubconf.py").is_file():
        parser.error("--dino-repo must point to a local DINOv2 checkout.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu or install CUDA-enabled PyTorch.")
    if args.output.exists():
        parser.error("--output must be a new directory")
    try:
        args.settings = Settings.from_dict(**json.loads(args.inference_config.read_text(encoding="utf-8")))
    except (OSError, TypeError, ValueError) as exc:
        parser.error(f"Invalid --inference-config: {exc}")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    return args


def main():
    args = arguments()
    root = args.dataset_root
    train_labels = labels(root / "labelsTr")
    train = group_images(root / "imagesTr", train_labels)
    test_labels = labels(root / "labelsTs") if args.evaluate or (root / "labelsTs").is_dir() else {}
    test = group_images(root / "imagesTs", test_labels)
    if train.keys() & test.keys():
        raise ValueError("Train/test splits share image IDs. Provide disjoint splits.")
    if args.episodes:
        episodes = json.loads(args.episodes.read_text(encoding="utf-8"))
        if (not isinstance(episodes, dict)
                or any(not isinstance(ids, list) or len(ids) != args.shots
                       or not all(isinstance(item, str) for item in ids) for ids in episodes.values())):
            raise ValueError("--episodes must map query IDs to lists of --shots support IDs.")
        case_ids = list(episodes)
    else:
        episodes = {}
        case_ids = sorted(test.keys() & test_labels.keys()) if args.evaluate else sorted(test)
        if args.evaluate and len(case_ids) < len(test):
            print(f"Skipped {len(test) - len(case_ids)} test images without matching labels.")
    case_ids = case_ids[:args.limit]
    if not case_ids:
        raise ValueError("No test images matched the requested input format or evaluation labels.")
    if set(case_ids) - test.keys() or (args.evaluate and set(case_ids) - test_labels.keys()):
        raise ValueError("An episode query is missing from the test images or required test labels.")

    if not episodes:
        selected = pick_supports(train, train_labels, args.shots, args.seed, args.support_id)
        shared_ids = [case_id for case_id, _, _ in selected]
        episodes = dict.fromkeys(case_ids, shared_ids)
    support_ids = {item for case_id in case_ids for item in episodes[case_id]}
    if support_ids - (train.keys() & train_labels.keys()):
        raise ValueError("An episode support is missing from the labeled training split.")
    if any(len(set(episodes[case_id])) != args.shots for case_id in case_ids):
        raise ValueError("Each episode must have distinct supports.")
    model = ReconstructedBFSEC(args.sam2_checkpoint, args.device, args.settings, args.dino_checkpoint, args.dino_repo)
    supports = {}
    predictions = args.output / "predictions"
    predictions.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, case_id in enumerate(case_ids, 1):
        ids = episodes[case_id]
        for support_id in ids:
            if support_id not in supports:
                rgb = read_image(train[support_id])
                supports[support_id] = model.encode_support(rgb, read_mask(train_labels[support_id]))
        result = model.predict(read_image(test[case_id]), [supports[support_id] for support_id in ids])
        output = predictions / f"{case_id}.png"
        if not cv2.imwrite(str(output), result.mask.astype(np.uint8) * 255):
            raise OSError(f"Could not write mask: {output}")
        row = {"case_id": case_id, "candidate": result.name, "support_ids": json.dumps(ids)}
        if args.evaluate:
            row["foreground_iou"] = iou(result.mask, read_mask(test_labels[case_id]))
        rows.append(row)
        print(f"[{index}/{len(case_ids)}] {case_id}", flush=True)

    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"shots": args.shots, "seed": args.seed, "queries": len(rows)}
    if args.evaluate:
        summary["foreground_miou_pct"] = float(100 * np.mean([row["foreground_iou"] for row in rows]))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
