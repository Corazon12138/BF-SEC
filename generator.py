from dataclasses import replace

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from bfsec import BFSEC, Candidate, EPS, SIZE, boundary_response, build_bank, ellipse, lab_image, pick_points, select_candidate


def smooth_map(response):
    blurred = cv2.GaussianBlur(response, (7, 7), 0)
    return (blurred - blurred.min()) / max(float(np.ptp(blurred)), EPS)


def box_for(response, cutoff, anchor, merge):
    _, groups, regions, _ = cv2.connectedComponentsWithStats((response >= cutoff).astype(np.uint8), connectivity=8)
    x, y = anchor.astype(int)
    group = groups[y, x]
    if not group:
        if len(regions) == 1:
            return np.array([[0, 0], [SIZE - 1, SIZE - 1]], dtype=np.float32)
        group = int(np.argmax(regions[1:, cv2.CC_STAT_AREA]) + 1)
    selected = regions[group:group + 1]
    if merge:
        areas = regions[:, cv2.CC_STAT_AREA]
        selected = regions[(areas >= areas[group] / 3) & (np.arange(len(areas)) != 0)]
    x0, y0 = selected[:, :2].min(axis=0)
    x1, y1 = (selected[:, :2] + selected[:, 2:4] - 1).max(axis=0)
    dx, dy = (x1 - x0) // 10, (y1 - y0) // 10
    return np.array([[max(0, x0 - dx), max(0, y0 - dy)],
                     [min(SIZE - 1, x1 + dx), min(SIZE - 1, y1 + dy)]], dtype=np.float32)


def prompt_bank(saliency, foreground, multiple_components):
    positives = pick_points(saliency, 8, 24)
    negatives = pick_points(-saliency, 4, 48)
    alternate = pick_points(foreground, 3, 24)
    bundles = [(np.concatenate((pos, negatives[:1])), [1, 1, 1, 0]) for pos in (positives[:3], alternate)]
    bundles.append((np.concatenate((positives[:2], negatives[:2])), [1, 1, 0, 0]))
    for response, positive, cutoffs in ((saliency, positives, (0.35, 0.55)), (foreground, alternate, (0.55, 0.70))):
        for cutoff in cutoffs:
            box = box_for(response, cutoff, positive[0], multiple_components)
            bundles.append((np.concatenate((box, positive[:1], negatives[:1])), [2, 3, 1, 0]))
    return np.stack([xy for xy, _ in bundles]), np.stack([tags for _, tags in bundles])


class ReconstructedBFSEC(BFSEC):
    @torch.inference_mode()
    def encode_support(self, rgb, mask):
        feature = self.features(rgb)
        support = super().encode_support(rgb, mask, feature)
        area = mask.astype(np.uint8)
        ring = cv2.dilate(area, ellipse(31)).astype(bool) & ~mask
        if ring.any():
            support = replace(support, background=F.normalize(feature[:, torch.from_numpy(ring).to(self.device)].mean(1), dim=0))
        _, _, stats, _ = cv2.connectedComponentsWithStats(area, connectivity=8)
        count = int((stats[1:, cv2.CC_STAT_AREA] >= mask.sum() / 8).sum())
        return replace(support, components=max(1, count))

    def seed(self, feature, support, foreground, background):
        saliency = smooth_map(torch.einsum("chw,c->hw", feature, foreground - background).cpu().numpy())
        foreground_map = smooth_map(torch.einsum("chw,c->hw", feature, foreground).cpu().numpy())
        points, labels = prompt_bank(saliency, foreground_map, int(np.median([s.components for s in support])) > 1)
        masks, confidence, _ = self.sam.predict(point_coords=points, point_labels=labels, multimask_output=True)
        masks = masks.reshape(-1, SIZE, SIZE).astype(bool)
        confidence = confidence.ravel()
        valid = masks.any(axis=(1, 2)) & np.isfinite(confidence)
        if not valid.any():
            return np.zeros((SIZE, SIZE), dtype=bool), 0.0
        masks = masks[valid]
        confidence = confidence[valid].clip(0, 1)
        flat = torch.from_numpy(masks).to(feature.device, dtype=feature.dtype).flatten(1)
        soft = torch.from_numpy(np.maximum(saliency - 0.5, 0) * 2).to(flat).flatten()
        intersection = flat @ soft
        overlap = (intersection / (flat.sum(1) + soft.sum() - intersection).clamp_min(1)).cpu().numpy()
        best = int(np.argmax(confidence + overlap))
        return masks[best], float(confidence[best])

    @torch.inference_mode()
    def predict(self, rgb, supports):
        if len(supports) not in (1, 5):
            raise ValueError("Expected 1 or 5 supports.")
        feature = self.features(rgb)
        normalized = F.normalize(feature, dim=0)
        self.sam.set_image(rgb)
        foreground = F.normalize(torch.stack([s.foreground for s in supports]).mean(0), dim=0)
        background = F.normalize(torch.stack([s.background for s in supports]).mean(0), dim=0)
        pooled = Candidate("pooled", *self.seed(normalized, supports, foreground, background))
        experts = [pooled] if len(supports) == 1 else [
            Candidate(f"expert{i}", *self.seed(normalized, [support], F.normalize(support.foreground, dim=0),
                                                F.normalize(support.background, dim=0)))
            for i, support in enumerate(supports, 1)
        ]
        boundary = boundary_response(rgb)
        bank, votes = build_bank(pooled, experts, boundary, self.settings)
        return select_candidate(bank, votes, pooled, supports, feature, lab_image(rgb), boundary, foreground,
                                self.settings.extent_rewards)
