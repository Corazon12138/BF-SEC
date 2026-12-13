import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F


SIZE = 256
EPS = 1e-6
FUSION_COST_TYPES = frozenset(("vote2", "vote3", "union"))
SEED_TYPES = FUSION_COST_TYPES | {"pooled", "vote4", "intersection", "pool_union_vote2", "pool_intersect_vote1"}


@dataclass(frozen=True)
class ExtentRewards:
    union: float
    vote2: float
    vote3_compact: float
    vote3_ambiguous: float
    vote3_both: float

    def __post_init__(self):
        if any(not math.isfinite(value) or value <= 0 for value in vars(self).values()):
            raise ValueError("Extent rewards must be finite, positive cost reductions.")


@dataclass(frozen=True)
class Settings:
    extent_rewards: ExtentRewards
    boundary_seeds: tuple[str, ...]
    morphology_seeds: tuple[str, ...]

    @classmethod
    def from_dict(cls, extent_rewards, boundary_seeds, morphology_seeds):
        for names in (boundary_seeds, morphology_seeds):
            if (not isinstance(names, list) or not all(isinstance(name, str) for name in names)
                    or "pooled" not in names or set(names) - SEED_TYPES or len(names) != len(set(names))):
                raise ValueError("Each seed list needs distinct candidate names, including pooled.")
        return cls(ExtentRewards(**extent_rewards), tuple(boundary_seeds), tuple(morphology_seeds))


@dataclass
class Candidate:
    name: str
    mask: np.ndarray
    confidence: float


@dataclass
class Support:
    foreground: torch.Tensor
    background: torch.Tensor
    lab_foreground: np.ndarray
    lab_background: np.ndarray
    saturation: float
    area: float
    compactness: float
    components: int = 1


def iou(a, b):
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 1.0


def compactness(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    return min(1.0, 4 * np.pi * mask.sum() / (perimeter * perimeter + EPS))


def lab_image(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def boundary_response(rgb):
    smooth = cv2.GaussianBlur(rgb.astype(np.float32) / 255, (0, 0), 1)
    dx, dy = cv2.Sobel(smooth, -1, 1, 0), cv2.Sobel(smooth, -1, 0, 1)
    magnitude = np.sqrt((dx * dx + dy * dy).sum(axis=2))
    return (magnitude - magnitude.min()) / max(float(np.ptp(magnitude)), EPS)


def ellipse(diameter):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))


def expand_to_boundary(mask, boundary, radius):
    dilated = cv2.dilate(mask.astype(np.uint8), ellipse(2 * radius + 1)).astype(bool)
    passable = mask | (dilated & (boundary <= 0.5))
    _, labels = cv2.connectedComponents(passable.astype(np.uint8), connectivity=8)
    return np.isin(labels, np.unique(labels[mask]))


def largest_component(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return labels == (stats[1:, cv2.CC_STAT_AREA].argmax() + 1) if n > 1 else mask


def composite(name, mask, proposals):
    score = max((item.confidence for item in proposals if iou(item.mask, mask) > 0.5), default=0.0)
    return Candidate(name, mask, score)


def build_bank(pooled, experts, boundary, settings):
    votes = np.sum([item.mask for item in experts], axis=0, dtype=np.uint8)
    shared = [pooled]
    if len(experts) > 1:
        union = votes >= 1
        vote2 = votes >= 2
        shared.extend(
            composite(name, mask, [pooled, *experts] if name.startswith("pool_") else experts)
            for name, mask in (
                ("union", union),
                ("vote2", vote2),
                ("vote3", votes >= 3),
                ("vote4", votes >= 4),
                ("intersection", votes == len(experts)),
                ("pool_union_vote2", pooled.mask | vote2),
                ("pool_intersect_vote1", pooled.mask & union),
            )
        )
    bank = shared.copy()
    for seed in shared:
        if not seed.mask.any():
            continue
        if seed.name in settings.boundary_seeds:
            for radius in (3, 5, 7):
                mask = expand_to_boundary(seed.mask, boundary, radius)
                bank.append(Candidate(f"{seed.name}_edge{radius}", mask, seed.confidence))
        if seed.name in settings.morphology_seeds:
            for width in (5, 9, 13):
                mask = cv2.morphologyEx(seed.mask.astype(np.uint8), cv2.MORPH_CLOSE, ellipse(width))
                bank.append(Candidate(f"{seed.name}_close{width}", mask.astype(bool), seed.confidence))
            bank.append(Candidate(f"{seed.name}_lcc", largest_component(seed.mask), seed.confidence))

    selected = []
    for item in sorted(bank, key=lambda candidate: -candidate.confidence):
        if item.mask.any() and all(iou(item.mask, other.mask) <= 0.98 for other in selected):
            selected.append(item)
    order = {item.name: index for index, item in enumerate(bank)}
    return sorted(selected, key=lambda item: order[item.name]) or [pooled], votes


def lab_margin(color, lab_fg, lab_bg):
    return float((np.linalg.norm(color - lab_bg) - np.linalg.norm(color - lab_fg)) / np.linalg.norm([100, 255, 255]))


def extent_offsets(saturation, shape, area, margin, confidence, rewards):
    compact = shape > 0.70 and area <= 0.20 and margin >= 0.08
    ambiguous = margin <= 0.25 and confidence >= 0.90
    vote3 = {(False, False): 0.0, (True, False): rewards.vote3_compact,
             (False, True): rewards.vote3_ambiguous, (True, True): rewards.vote3_both}
    return {
        "union": -rewards.union if saturation < 0.08 and area <= 0.20 else 0.0,
        "vote2": -rewards.vote2 if shape < 0.35 else 0.0,
        "vote3": -vote3[compact, ambiguous],
    }


def cost_ranks(values):
    return np.column_stack([np.unique(-cue, return_inverse=True)[1] for cue in values.T]).sum(axis=1)


def agreement_cost(mask, disputed):
    return float(disputed.mean()) * (np.count_nonzero(mask & disputed) / max(1, np.count_nonzero(mask)))


def select_candidate(bank, votes, pooled, supports, feature, lab, boundary, fg, rewards):
    if len(bank) == 1:
        return bank[0]
    lab_fg = np.mean([s.lab_foreground for s in supports], axis=0)
    lab_bg = np.mean([s.lab_background for s in supports], axis=0)
    support_area = np.mean([s.area for s in supports])
    support_shape = np.mean([s.compactness for s in supports])
    pooled_margin = lab_margin(lab[pooled.mask].mean(axis=0), lab_fg, lab_bg) if pooled.mask.any() else 0.0
    guards = extent_offsets(np.mean([s.saturation for s in supports]), support_shape,
                            pooled.mask.mean(), pooled_margin, pooled.confidence, rewards)
    masks = torch.from_numpy(np.stack([item.mask for item in bank])).to(feature.device, dtype=feature.dtype)
    embeddings = F.normalize(masks.flatten(1) @ feature.flatten(1).T, dim=1)
    foreground = (embeddings @ fg).cpu().numpy()
    evidence = []
    offsets = []
    disputed = (votes > 0) & (votes < len(supports))
    for item, fg_score in zip(bank, foreground):
        mask = item.mask
        area = float(mask.mean())
        margin = lab_margin(lab[mask].mean(axis=0), lab_fg, lab_bg)
        contour = mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                                    borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        shape = -abs(np.log((area + EPS) / (support_area + EPS))) - abs(compactness(mask) - support_shape)
        fit = float(boundary[contour].mean()) if contour.any() else 0.0
        cues = (fg_score, margin, fit, shape)
        evidence.append(cues if len(supports) == 1 else (*cues, item.confidence))
        eligible = len(supports) > 1 and item.name in FUSION_COST_TYPES
        offsets.append(agreement_cost(mask, disputed) + guards[item.name] if eligible else 0.0)
    costs = cost_ranks(np.asarray(evidence)) + np.asarray(offsets)
    return bank[int(np.argmin(costs))]


def pick_points(response, count, radius):
    y_grid, x_grid = np.ogrid[:response.shape[0], :response.shape[1]]
    scores = response.copy()
    points = []
    for _ in range(count):
        y, x = np.unravel_index(np.argmax(scores), scores.shape)
        if not np.isfinite(scores[y, x]):
            break
        points.append((x, y))
        scores[(y_grid - y) ** 2 + (x_grid - x) ** 2 <= radius ** 2] = -np.inf
    return np.asarray(points, dtype=np.float32).reshape(-1, 2)


class BFSEC:
    def __init__(self, sam2_checkpoint: Path, device: str, settings: Settings,
                 dino_checkpoint: Path | None = None, dino_repo: Path | None = None):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.device = torch.device(device)
        self.settings = settings
        cached_repo = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        local_repo = dino_repo or (cached_repo if cached_repo.is_dir() else None)
        if local_repo is None:
            self.dino = torch.hub.load("facebookresearch/dinov2:main", "dinov2_vitb14",
                                       pretrained=dino_checkpoint is None, trust_repo=True)
        else:
            self.dino = torch.hub.load(str(local_repo), "dinov2_vitb14", source="local",
                                       pretrained=dino_checkpoint is None)
        if dino_checkpoint is not None:
            self.dino.load_state_dict(torch.load(dino_checkpoint, map_location="cpu", weights_only=True))
        self.dino.eval().requires_grad_(False).to(self.device)
        sam = build_sam2("configs/sam2/sam2_hiera_l.yaml", str(sam2_checkpoint),
                         device=self.device, apply_postprocessing=False)
        self.sam = SAM2ImagePredictor(sam.eval().requires_grad_(False))
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def features(self, rgb):
        grid = SIZE // 14
        image = cv2.resize(rgb, (grid * 14, grid * 14), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(image).to(self.device, dtype=torch.float32).permute(2, 0, 1)[None]
        patches, = self.dino.get_intermediate_layers((x / 255 - self.mean) / self.std,
                                                      n=1, reshape=True)
        return F.interpolate(patches, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0]

    @torch.inference_mode()
    def encode_support(self, rgb, mask, feature=None):
        if not mask.any() or mask.all():
            raise ValueError("A support mask must contain foreground and background.")
        feature = self.features(rgb) if feature is None else feature
        select = torch.from_numpy(mask).to(self.device)
        foreground = F.normalize(feature[:, select].mean(1), dim=0)
        background = F.normalize(feature[:, ~select].mean(1), dim=0)
        lab = lab_image(rgb)
        saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
        return Support(foreground, background, lab[mask].mean(0), lab[~mask].mean(0),
                       float(saturation.mean() / 255), float(mask.mean()), compactness(mask))

