"""MOSS-Image layout prompt builder (no ComfyUI dependencies).

Builds the same JSON as ComfyUI's built-in "MOSS-Image Layout Prompt" node:

    {"summary": {"caption": "<whole scene>"},
     "items": [{"label": "object", "caption": "<box prompt>", "bbox": [ymin, xmin, ymax, xmax]}],
     "bbox_coord_space": "abs_centralized",
     "bbox_format": "yxyx"}

`abs_centralized` = absolute pixels with the canvas centre as the origin (x right, y down),
so on a 1024x1024 canvas coordinates run -512..512. Source: OpenMOSS/MOSS-Image USERGUIDE.md.
"""
import json
import math


def parse_boxes(data):
    """The editor's `bbox_data` (JSON list, coordinates normalised 0..1, top-left origin)
    -> clean list of {x0,y0,x1,y1,caption,strength,feather,context,subtract}. Invalid entries are dropped.
    `subtract` boxes (red in the editor) cut their area out of every other box. `feather`: px the box fades out over
    past its edge, `context`: px of picture around it in per-box passes; None = auto (see auto_feather / Invoke's auto context)."""
    try:
        raw = json.loads(data) if isinstance(data, (str, bytes)) else data
    except (TypeError, ValueError):
        return []
    if not isinstance(raw, list):
        return []
    out = []
    for b in raw:
        if not isinstance(b, dict):
            continue
        try:
            x0 = float(b["x"]); y0 = float(b["y"])
            x1 = x0 + float(b["w"]); y1 = y0 + float(b["h"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
            continue
        x0, x1 = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
        y0, y1 = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
        if x1 <= x0 or y1 <= y0:
            continue
        try:
            strength = b.get("strength")
            strength = None if strength in (None, "") else min(max(float(strength), 0.0), 1.0)
            if strength is not None and not math.isfinite(strength):
                strength = None
        except (TypeError, ValueError):
            strength = None
        feather, context = _px(b.get("feather"), 512), _px(b.get("context"), 2048)
        out.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1,
                    "caption": str(b.get("caption") or "").strip(), "strength": strength, "feather": feather, "context": context,
                    "subtract": b.get("subtract") is True})
    return out


def _floor(v):
    return math.floor(round(v, 4))


def _ceil(v):
    return math.ceil(round(v, 4))


def _rect(b, width, height):
    """Enclosing pixel rect of a parsed box, or None when it covers no pixel."""
    x0, x1 = max(0, _floor(b["x0"] * width)), min(width, _ceil(b["x1"] * width))
    y0, y1 = max(0, _floor(b["y0"] * height)), min(height, _ceil(b["y1"] * height))
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def box_rects(bbox_data, width, height, subtract=False):
    """Pixel rectangles (x0, y0, x1, y1) of the boxes on a width x height image, top-left origin.
    Used to turn the boxes into a mask; same enclosing floor/ceil maths as the layout JSON.
    subtract=False: the normal boxes; True: the subtraction (cut) boxes."""
    rects = (_rect(b, width, height) for b in parse_boxes(bbox_data) if b["subtract"] == subtract)
    return [r for r in rects if r]


def _ramp(height, width, rect, fade):
    """1 inside rect, easing (smoothstep) to 0 over `fade` px outside it, rounded at the corners."""
    import numpy as np

    x0, y0, x1, y1 = rect
    if fade <= 0:
        m = np.zeros((height, width), dtype="float32")
        m[y0:y1, x0:x1] = 1.0
        return m
    xs = np.arange(width, dtype="float32")[None, :] + 0.5
    ys = np.arange(height, dtype="float32")[:, None] + 0.5
    d = np.hypot(np.maximum(np.maximum(x0 - xs, xs - x1), 0), np.maximum(np.maximum(y0 - ys, ys - y1), 0))
    t = np.clip(1.0 - d / fade, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype("float32")


def _px(v, top):
    try:
        return None if v in (None, "") else int(min(max(float(v), 0.0), top))
    except (TypeError, ValueError, OverflowError):
        return None


def auto_feather(rect, auto=1.0):
    """Feather (px) for a box with none set: 3.6 x sqrt(its smaller side), times `auto` (the node's auto percent / 100).
    It grows slower than the box, so a small box gets a bigger share of its size (144 px side -> 43 px = 30%) and a big
    one a wider band in px (240 px -> 56 px = 23%, 864 px -> 106 px)."""
    x0, y0, x1, y1 = rect
    return int(round(auto * 3.6 * math.sqrt(min(x1 - x0, y1 - y0))))


def box_mask(bbox_data, width, height, auto=0.0):
    """Float32 (height, width) numpy mask: the normal boxes minus the subtraction boxes. Each box fades out over its own
    `feather` px past its edge (auto_feather for boxes that have none), so what the edit draws up to the edge blends in."""
    import numpy as np

    m = np.zeros((height, width), dtype="float32")
    for b in parse_boxes(bbox_data):
        r = None if b["subtract"] else _rect(b, width, height)
        if r:
            m = np.maximum(m, _ramp(height, width, r, auto_feather(r, auto) if b["feather"] is None else b["feather"]))
    for x0, y0, x1, y1 in box_rects(bbox_data, width, height, subtract=True):
        m[y0:y1, x0:x1] = 0.0
    return m


def cut_mask(bbox_data, width, height):
    """Float32 (height, width) numpy mask: what the subtraction boxes took out of the normal boxes
    (box_mask + cut_mask = the full normal boxes)."""
    import numpy as np

    full = np.zeros((height, width), dtype="float32")
    for x0, y0, x1, y1 in box_rects(bbox_data, width, height):
        full[y0:y1, x0:x1] = 1.0
    return full - box_mask(bbox_data, width, height)


def _cuts(rect, cuts):
    """The parts of the cut rects that fall inside `rect`, as [x0, y0, x1, y1] lists."""
    x0, y0, x1, y1 = rect
    out = []
    for cx0, cy0, cx1, cy1 in cuts:
        r = [max(x0, cx0), max(y0, cy0), min(x1, cx1), min(y1, cy1)]
        if r[2] > r[0] and r[3] > r[1]:
            out.append(r)
    return out


def build_prompt(bbox_data, width, height, prompt=""):
    """-> MOSS-Image layout JSON when there are boxes, otherwise the plain prompt."""
    items = []
    for b in parse_boxes(bbox_data):
        if b["subtract"]:  # cuts only shape the masks; the model gets no item for them
            continue
        # Pixel edges enclosing the box, origin at the canvas centre (same maths as the core node).
        ymin = _floor(b["y0"] * height) - height // 2
        xmin = _floor(b["x0"] * width) - width // 2
        ymax = _ceil(b["y1"] * height) - height // 2
        xmax = _ceil(b["x1"] * width) - width // 2
        if ymax <= ymin or xmax <= xmin:
            continue
        items.append({"label": "object", "caption": b["caption"], "bbox": [ymin, xmin, ymax, xmax]})
    if not items:
        return prompt
    doc = {"summary": {"caption": prompt.strip()}, "items": items,
           "bbox_coord_space": "abs_centralized", "bbox_format": "yxyx"}
    return json.dumps(doc, ensure_ascii=False, separators=(",", ":"))


def build_passes(bbox_data, width, height, prompt="", auto=0.0):
    """One edit pass per normal box, in order -> JSON list of {"rect": [x0, y0, x1, y1] (px), "prompt": layout prompt
    with just that box, "strength": the box's own strength or null, "feather": px it fades out over past its edge, "context_px": its own context px or null, "auto": the auto percent / 100 (scales Invoke's auto context), "cut": [[x0, y0, x1, y1], ...] the parts of the
    subtraction boxes inside rect (only when there are any)}. [] when there are no boxes.
    A box that the cuts cover completely gets no pass."""
    cuts = box_rects(bbox_data, width, height, subtract=True)
    out = []
    for b in parse_boxes(bbox_data):
        r = None if b["subtract"] else _rect(b, width, height)
        if not r:
            continue
        cut = _cuts(r, cuts)
        if cut and _covered(r, cut):
            continue
        one = [{"x": b["x0"], "y": b["y0"], "w": b["x1"] - b["x0"], "h": b["y1"] - b["y0"], "caption": b["caption"]}]
        p = {"rect": list(r), "prompt": build_prompt(one, width, height, prompt), "strength": b["strength"],
             "feather": auto_feather(r, auto) if b["feather"] is None else b["feather"], "context_px": b["context"], "auto": auto,
             "caption": b["caption"], "summary": prompt.strip()}
        if cut:
            p["cut"] = cut
        out.append(p)
    return json.dumps(out, separators=(",", ":"))


def _covered(rect, cuts):
    """True when the cuts leave no pixel of rect."""
    import numpy as np

    x0, y0, x1, y1 = rect
    m = np.ones((y1 - y0, x1 - x0), dtype=bool)
    for cx0, cy0, cx1, cy1 in cuts:
        m[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = False
    return not m.any()


MASK_MODES = ("boxes + masks", "boxes only", "masks only", "whole image")


def soften_mask(arr, grow=0, feather=0):
    """arr: 2-D float numpy array in [0,1] (1 = regenerate). Returns it grown by `grow` px then
    blurred by `feather` px (soft edge for Differential Diffusion). Works on a 1/8 size copy."""
    import numpy as np
    from PIL import Image, ImageFilter

    if (grow <= 0 and feather <= 0) or not arr.any():
        return arr
    h, w = arr.shape
    s = 8
    small = Image.fromarray((np.clip(arr, 0, 1) * 255).astype("uint8"), "L")
    small = small.resize((max(1, w // s), max(1, h // s)), Image.BILINEAR)
    g = int(round(grow / s))
    if g > 0:
        small = small.filter(ImageFilter.MaxFilter(2 * g + 1))
    big = small.resize((w, h), Image.BILINEAR)
    if feather > 0:
        big = big.filter(ImageFilter.GaussianBlur(feather / 2.5))
    out = np.asarray(big, dtype="float32") / 255.0
    return np.maximum(out, 0.0) if grow <= 0 else out


def combine_mask(mode, box_mask, alpha_mask, ext_mask):
    """Each argument is a 2-D float array (or None). Returns the pre-softening mask."""
    import numpy as np

    if mode == "whole image":
        return np.ones_like(box_mask)
    parts = []
    if mode in ("boxes + masks", "boxes only"):
        parts.append(box_mask)
    if mode in ("boxes + masks", "masks only"):
        parts += [m for m in (alpha_mask, ext_mask) if m is not None]
    return np.maximum.reduce(parts) if parts else np.zeros_like(box_mask)
