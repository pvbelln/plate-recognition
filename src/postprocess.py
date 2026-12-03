from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

# 31 Chinese province abbreviations
PROVINCE_CHARS = frozenset(
    "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"
)
SPECIAL_SUFFIX_CHARS = frozenset("港澳学挂警领使临")
UPPER_LETTERS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
VALID_SECOND_LETTERS = frozenset("ABCDEFGHJKLMNPQRSTUVWXYZO")  # O allowed for gov/police plates
DIGITS = frozenset("0123456789")
ALNUM = UPPER_LETTERS | DIGITS


def _log_add_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def plate_grammar_bonus(text: str, plate_type: str = "") -> float:
    """Return a log-probability bonus/penalty reflecting Chinese license plate syntax.

    Designed as a soft prior: strong enough to rescue a dropped/duplicated character
    (e.g. '京56789' -> '京Q56789' or '皖ADD04219' -> '皖AD04219') when the acoustic/visual
    evidence is close, without overriding genuinely strong model predictions.
    """
    n = len(text)
    if n == 0:
        return -10.0

    # Diplomatic plates: e.g. '212597使', '粤A0012领', '使212597'
    if any(ch in ("使", "领") for ch in text):
        if n == 7 and (text[-1] in ("使", "领") or text[0] in ("使", "领")):
            return 1.2
        return -1.0

    # Tractor green plate: e.g. '0123456' or province + 7 chars
    if plate_type == "拖拉机绿牌" and n in (7, 8):
        return 0.5

    # Standard 7-char plate: [Province][Letter][5 alnum/special]
    if n == 7:
        score = 0.0
        if text[0] in PROVINCE_CHARS:
            score += 1.0
        else:
            score -= 1.5
        if text[1] in VALID_SECOND_LETTERS:
            score += 1.0
        elif text[1] in DIGITS:
            score -= 2.2
        else:
            score -= 1.5
        # Middle 4 chars must be alphanumeric (no Chinese chars)
        for ch in text[2:6]:
            if ch in ALNUM:
                score += 0.15
            else:
                score -= 2.0
        # Last char can be alphanumeric or special suffix (挂/学/港/澳/警)
        if text[6] in ALNUM or text[6] in SPECIAL_SUFFIX_CHARS:
            score += 0.15
        else:
            score -= 2.0

        # If model thinks it's an NEV plate, 7 chars is slightly less likely than 8
        if "新能源" in plate_type:
            score -= 0.6
        return score

    # New-energy 8-char plate: [Province][Letter][6 alnum]
    if n == 8:
        score = 0.0
        if text[0] in PROVINCE_CHARS:
            score += 1.0
        else:
            score -= 1.5
        if text[1] in VALID_SECOND_LETTERS:
            score += 1.0
        elif text[1] in DIGITS:
            score -= 2.2
        else:
            score -= 1.5
        for ch in text[2:]:
            if ch in ALNUM:
                score += 0.12
            else:
                score -= 2.0
        # NEV small car: 3rd char is typically D or F; NEV large car: 8th char is typically D or F
        if text[2] in ("D", "F") or text[7] in ("D", "F"):
            score += 0.5
        if "新能源" in plate_type:
            score += 0.6
        else:
            # Blue/yellow/black plates are normally 7 chars, not 8
            score -= 0.7
        return score

    # Illegal lengths (<7 or >8) receive strong penalty
    if n == 6:
        return -2.8
    if n == 9:
        return -3.0
    return -4.5


def ctc_prefix_beam_search(
    probs: np.ndarray,
    idx_to_char: Sequence[str],
    plate_type: str = "",
    beam_width: int = 12,
    topk_per_step: int = 6,
    use_grammar: bool = True,
) -> tuple[str, float]:
    """CTC prefix beam search on a single sample probability matrix of shape (T, C).

    Returns (best_text, confidence_in_0_1).
    """
    t_steps, num_classes = probs.shape
    eps = 1e-12
    log_probs = np.log(np.clip(probs, eps, 1.0))

    # Map: prefix (tuple of char indices) -> (log_p_blank, log_p_non_blank)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(t_steps):
        lp = log_probs[t]
        # Prune vocabulary to top-K indices + blank (0) for fast pure-NumPy execution
        if num_classes > topk_per_step + 1:
            top_ids = np.argpartition(-lp[1:], topk_per_step)[:topk_per_step] + 1
            cand_ids = [0] + [int(i) for i in top_ids if lp[i] > -8.0]
        else:
            cand_ids = list(range(num_classes))

        next_beams: dict[tuple[int, ...], tuple[float, float]] = {}

        for prefix, (pb, pnb) in beams.items():
            p_total = _log_add_exp(pb, pnb)
            last_char = prefix[-1] if prefix else -1

            for c in cand_ids:
                p_c = float(lp[c])
                if c == 0:
                    nb_b, nb_nb = next_beams.get(prefix, (-math.inf, -math.inf))
                    next_beams[prefix] = (_log_add_exp(nb_b, p_total + p_c), nb_nb)
                elif c == last_char:
                    # Extending same char without blank stays on same prefix
                    nb_b, nb_nb = next_beams.get(prefix, (-math.inf, -math.inf))
                    next_beams[prefix] = (nb_b, _log_add_exp(nb_nb, pnb + p_c))
                    # Extending same char after blank adds a new repeated char
                    if pb > -math.inf:
                        new_prefix = prefix + (c,)
                        n2_b, n2_nb = next_beams.get(new_prefix, (-math.inf, -math.inf))
                        next_beams[new_prefix] = (n2_b, _log_add_exp(n2_nb, pb + p_c))
                else:
                    new_prefix = prefix + (c,)
                    n2_b, n2_nb = next_beams.get(new_prefix, (-math.inf, -math.inf))
                    next_beams[new_prefix] = (n2_b, _log_add_exp(n2_nb, p_total + p_c))

        # Keep top beam_width prefixes by total log-probability
        if len(next_beams) > beam_width:
            scored = sorted(
                next_beams.items(),
                key=lambda kv: _log_add_exp(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_width]
            beams = dict(scored)
        else:
            beams = next_beams

    if not beams:
        return "", 0.0

    best_text = ""
    best_score = -math.inf
    best_raw_lp = -math.inf

    for prefix, (pb, pnb) in beams.items():
        raw_lp = _log_add_exp(pb, pnb)
        text = "".join(idx_to_char[i] for i in prefix if 0 < i < len(idx_to_char))
        bonus = plate_grammar_bonus(text, plate_type) if use_grammar else 0.0
        total_score = raw_lp + bonus
        if total_score > best_score:
            best_score = total_score
            best_text = text
            best_raw_lp = raw_lp

    # Convert sequence log-prob into an intuitive per-character geometric mean confidence in [0, 1]
    if not best_text:
        return "", 0.0
    conf = float(math.exp(best_raw_lp / max(1, len(best_text))))
    conf = max(0.0, min(1.0, conf))
    return best_text, conf


def refine_plate_type(
    crop_bgr: np.ndarray,
    text: str,
    type_probs: np.ndarray,
    plate_types: Sequence[str],
) -> tuple[str, float]:
    """Refine predicted plate type using HSV background color analysis + plate length/suffix cues.

    Specifically fixes dark-blue plates being misclassified as black plates ('黑色车牌').
    """
    tid = int(np.argmax(type_probs))
    pred_type = plate_types[tid] if 0 <= tid < len(plate_types) else ""
    pred_conf = float(type_probs[tid]) if 0 <= tid < len(type_probs) else 0.0

    if crop_bgr.size == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 16:
        return pred_type, pred_conf

    # Extract central interior region (avoid outer mounting frame/bumper)
    h, w = crop_bgr.shape[:2]
    inner = crop_bgr[int(h * 0.16) : int(h * 0.84), int(w * 0.08) : int(w * 0.92)]
    if inner.size == 0:
        return pred_type, pred_conf

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    # Exclude bright white character strokes (high V, low S)
    non_white = ~((hsv[:, :, 2] > 165) & (hsv[:, :, 1] < 48))
    if int(np.sum(non_white)) < 20:
        return pred_type, pred_conf

    bg_bgr = inner[non_white]
    bg_hsv = hsv[non_white]

    mean_b = float(bg_bgr[:, 0].mean())
    mean_g = float(bg_bgr[:, 1].mean())
    mean_r = float(bg_bgr[:, 2].mean())

    # OpenCV Hue range: [0, 179]. Blue is ~[95, 135], Green is ~[35, 90], Yellow is ~[14, 36]
    h_ch = bg_hsv[:, 0]
    s_ch = bg_hsv[:, 1]
    v_ch = bg_hsv[:, 2]

    blue_ratio = float(np.mean((h_ch >= 92) & (h_ch <= 138) & (s_ch >= 40) & (v_ch >= 22)))
    green_ratio = float(np.mean((h_ch >= 38) & (h_ch <= 90) & (s_ch >= 45) & (v_ch >= 35)))
    yellow_ratio = float(np.mean((h_ch >= 14) & (h_ch <= 37) & (s_ch >= 65) & (v_ch >= 55)))

    has_black_suffix = any(ch in ("港", "澳", "使", "领") for ch in text)

    # Rule 1: Fix dark-blue plates misclassified as '黑色车牌'
    if pred_type == "黑色车牌" and not has_black_suffix:
        if (blue_ratio >= 0.45 and (mean_b - mean_r) >= 16.0) or (
            blue_ratio >= 0.30 and (mean_b - mean_r) >= 24.0
        ):
            if "普通蓝牌" in plate_types:
                blue_idx = plate_types.index("普通蓝牌")
                corrected_conf = max(float(type_probs[blue_idx]), min(0.95, 0.55 + 0.4 * blue_ratio))
                return "普通蓝牌", corrected_conf

    # Rule 2: 8-char NEV plate with strong green background misclassified as blue/black
    if len(text) == 8 and pred_type in ("普通蓝牌", "黑色车牌") and green_ratio >= 0.35:
        if "新能源小型车" in plate_types:
            nev_idx = plate_types.index("新能源小型车")
            return "新能源小型车", max(float(type_probs[nev_idx]), 0.75)

    # Rule 3: 7-char plate with strong yellow background misclassified as NEV
    if len(text) == 7 and "新能源" in pred_type and yellow_ratio >= 0.45 and green_ratio < 0.25:
        if "单层黄牌" in plate_types:
            y_idx = plate_types.index("单层黄牌")
            return "单层黄牌", max(float(type_probs[y_idx]), 0.75)

    return pred_type, pred_conf


def build_tta_crops(crop_bgr: np.ndarray) -> list[np.ndarray]:
    """Generate lightweight multi-view TTA crops for difficult / low-confidence plates.

    View 0: original crop
    View 1: slightly tighter inner crop (strips outer bumper/frame padding)
    View 2: CLAHE contrast-enhanced + lightly sharpened crop (aids dark/blurry plates)
    """
    h, w = crop_bgr.shape[:2]
    views = [crop_bgr]

    # View 1: tighter crop (trim 4% x, 5% y)
    dx = max(1, int(round(w * 0.04)))
    dy = max(1, int(round(h * 0.05)))
    if w - 2 * dx >= 24 and h - 2 * dy >= 12:
        views.append(crop_bgr[dy : h - dy, dx : w - dx])

    # View 2: CLAHE on L-channel in LAB space + mild unsharp mask
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 2))
    l_eq = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(enhanced, 1.35, blur, -0.35, 0)
    views.append(sharpened)

    return views


def needs_tta(text: str, rec_conf: float, probs: np.ndarray) -> bool:
    """Decide whether a plate should trigger multi-view TTA."""
    if len(text) not in (7, 8):
        return True
    if rec_conf < 0.90:
        return True
    # Also trigger if first character (province) is not a province char (unless diplomatic)
    if text[0] not in PROVINCE_CHARS and not any(c in ("使", "领") for c in text):
        return True
    if len(text) >= 2 and text[1] not in VALID_SECOND_LETTERS and not any(c in ("使", "领") for c in text):
        return True
    # Check if early timesteps have ambiguity (max non-blank prob < 0.85)
    early_non_blank = probs[: max(4, probs.shape[0] // 5), 1:]
    if early_non_blank.size > 0 and float(early_non_blank.max()) < 0.85:
        return True
    return False


def merge_and_filter_boxes(
    boxes: list[tuple[int, int, int, int]],
    scores: list[float],
    img_w: int,
    img_h: int,
) -> list[tuple[tuple[int, int, int, int], float]]:
    """Suppress nested duplicate boxes and merge split-half boxes on large plates.

    Solves cases where a very large plate is detected as overlapping left-half + right-half boxes.
    """
    if not boxes:
        return []

    items = [[list(b), float(s)] for b, s in zip(boxes, scores)]
    items.sort(key=lambda x: x[1], reverse=True)

    # Step 1: Merge horizontally split overlapping halves of the same plate
    merged = True
    while merged:
        merged = False
        n = len(items)
        for i in range(n):
            if merged:
                break
            b1, s1 = items[i]
            x1a, y1a, x2a, y2a = b1
            wa, ha = max(1, x2a - x1a), max(1, y2a - y1a)
            for j in range(i + 1, n):
                b2, s2 = items[j]
                x1b, y1b, x2b, y2b = b2
                wb, hb = max(1, x2b - x1b), max(1, y2b - y1b)

                ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
                ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
                iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
                if iw == 0 or ih == 0:
                    continue

                y_overlap = ih / min(ha, hb)
                x_overlap = iw / min(wa, wb)
                height_ratio = min(ha, hb) / max(ha, hb)

                # Two boxes on the same horizontal band with significant x-overlap
                if y_overlap >= 0.72 and height_ratio >= 0.75 and x_overlap >= 0.30:
                    ux1, uy1 = min(x1a, x1b), min(y1a, y1b)
                    ux2, uy2 = max(x2a, x2b), max(y2a, y2b)
                    uw, uh = max(1, ux2 - ux1), max(1, uy2 - uy1)
                    union_ar = uw / uh
                    # Standard single-layer Chinese plates have aspect ratio ~2.2 - 4.2
                    if 1.8 <= union_ar <= 5.2:
                        items[i] = [[ux1, uy1, ux2, uy2], max(s1, s2)]
                        items.pop(j)
                        merged = True
                        break

    # Step 2: Suppress nested / heavily contained boxes (IoA > 0.65)
    kept: list[tuple[tuple[int, int, int, int], float]] = []
    for b, s in items:
        x1, y1, x2, y2 = b
        area = max(1, (x2 - x1) * (y2 - y1))
        suppress = False
        for kb, _ in kept:
            kx1, ky1, kx2, ky2 = kb
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            karea = max(1, (kx2 - kx1) * (ky2 - ky1))
            if inter / min(area, karea) > 0.65:
                suppress = True
                break
        if not suppress:
            cx1 = max(0, min(img_w - 1, x1))
            cy1 = max(0, min(img_h - 1, y1))
            cx2 = max(cx1 + 1, min(img_w, x2))
            cy2 = max(cy1 + 1, min(img_h, y2))
            kept.append(((cx1, cy1, cx2, cy2), s))

    return kept


def is_valid_plate_result(text: str, rec_conf: float, det_conf: float) -> bool:
    """Filter out obvious non-plate false positives (signs, headers, watermarks)."""
    n = len(text)
    if n < 5 or rec_conf < 0.50:
        return False
    if n < 7:
        # 5-6 chars are almost always false positives unless both det & rec are very high
        if det_conf < 0.75 or rec_conf < 0.85:
            return False
    if n > 8 and rec_conf < 0.80:
        return False
    if det_conf < 0.45 and rec_conf < 0.78:
        return False
    return True


def extract_context_crop(
    image_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    pad_x_ratio: float = 0.16,
    pad_y_ratio: float = 0.24,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Extract an expanded context crop around a detected bbox so skewed plate corners stay inside."""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    px = int(round(bw * pad_x_ratio))
    py = int(round(bh * pad_y_ratio))
    cx1 = max(0, x1 - px)
    cy1 = max(0, y1 - py)
    cx2 = min(w, x2 + px)
    cy2 = min(h, y2 + py)
    return image_bgr[cy1:cy2, cx1:cx2].copy(), (cx1, cy1, cx2, cy2)


def warp_plate_from_corners(
    context_crop_bgr: np.ndarray,
    corners_norm: np.ndarray,
    out_w: int = 168,
    out_h: int = 48,
    expand_x: float = 0.07,
    expand_y: float = 0.06,
) -> np.ndarray | None:
    """Perspective-warp a plate given 4 normalized corners [TL, TR, BR, BL] in [0, 1].

    Applies a gentle outward expansion around the quad centroid so edge character
    strokes have breathing room and are never clipped.
    """
    h, w = context_crop_bgr.shape[:2]
    pts = np.asarray(corners_norm, dtype=np.float32).reshape(4, 2).copy()
    pts[:, 0] *= float(w)
    pts[:, 1] *= float(h)

    # Geometry sanity checks
    if not (pts[0, 0] < pts[1, 0] and pts[3, 0] < pts[2, 0]):
        return None
    if not (pts[0, 1] < pts[3, 1] and pts[1, 1] < pts[2, 1]):
        return None

    if not cv2.isContourConvex(pts.astype(np.float32)):
        return None
    area = float(cv2.contourArea(pts))
    if area < 0.12 * (w * h):
        return None

    top_w = float(np.linalg.norm(pts[1] - pts[0]))
    bot_w = float(np.linalg.norm(pts[2] - pts[3]))
    left_h = float(np.linalg.norm(pts[3] - pts[0]))
    right_h = float(np.linalg.norm(pts[2] - pts[1]))
    avg_w = 0.5 * (top_w + bot_w)
    avg_h = 0.5 * (left_h + right_h)
    if avg_h < 6.0 or avg_w < 16.0:
        return None
    ar = avg_w / avg_h
    if ar < 1.4 or ar > 6.5:
        return None

    # Gently expand quad outward along top/bottom & left/right edge vectors to preserve edge chars
    if expand_x > 0.0 or expand_y > 0.0:
        tl, tr, br, bl = pts[0], pts[1], pts[2], pts[3]
        vx_top = (tr - tl) * (expand_x * 0.5)
        vx_bot = (br - bl) * (expand_x * 0.5)
        vy_left = (bl - tl) * (expand_y * 0.5)
        vy_right = (br - tr) * (expand_y * 0.5)
        pts = np.stack(
            [
                tl - vx_top - vy_left,
                tr + vx_top - vy_right,
                br + vx_bot + vy_right,
                bl - vx_bot + vy_left,
            ],
            axis=0,
        ).astype(np.float32)

    dst = np.array(
        [
            [0.0, 0.0],
            [float(out_w - 1), 0.0],
            [float(out_w - 1), float(out_h - 1)],
            [0.0, float(out_h - 1)],
        ],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(pts, dst)
    warped = cv2.warpPerspective(
        context_crop_bgr,
        mat,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped
