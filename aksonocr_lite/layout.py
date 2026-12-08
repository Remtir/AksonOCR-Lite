"""Layout analysis: PP-DocLayoutV3 (RT-DETR with mask and reading-order heads), PaddleX post-processing."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ._vendor.paddlex_layout import LayoutAnalysisProcess
from .models import session

LABELS = ["abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title",
          "figure_title", "footer", "footer_image", "footnote", "formula_number", "header", "header_image",
          "image", "inline_formula", "number", "paragraph_title", "reference", "reference_content", "seal",
          "table", "text", "vertical_text", "vision_footnote"]
SIZE = 800
_TOP_BAND_LABELS = frozenset({"header", "header_image"})
_BOT_BAND_LABELS = frozenset({"footer", "footer_image"})


@dataclass
class Block:
    label: str
    score: float
    bbox: list[float]            # x0, y0, x1, y1 in page pixels
    order: float | None = None   # reading order (None for labels the model does not order)
    poly: list[list[float]] | None = None
    extra: dict = field(default_factory=dict)


class LayoutDetector:
    def __init__(self, device: str = "auto", threshold: float = 0.1, nms: bool = True,
                 merge_bboxes_mode: str = "large", unclip_ratio=None):
        self.sess = session("layout.onnx", device)
        self.names = [i.name for i in self.sess.get_inputs()]
        self.post = LayoutAnalysisProcess(labels=LABELS, scale_size=[SIZE, SIZE])
        self.kw = dict(threshold=threshold, layout_nms=nms, layout_unclip_ratio=unclip_ratio,
                       layout_merge_bboxes_mode=merge_bboxes_mode, layout_shape_mode="auto",
                       filter_overlap_boxes=True, skip_order_labels=None)

    def __call__(self, img_bgr: np.ndarray) -> list[Block]:
        h, w = img_bgr.shape[:2]
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        feeds = {"im_shape": np.array([[SIZE, SIZE]], np.float32),
                 "image": x.transpose(2, 0, 1)[None],
                 "scale_factor": np.array([[SIZE / h, SIZE / w]], np.float32)}
        boxes, num, masks = self.sess.run(None, {k: feeds[k] for k in self.names})
        n = int(num[0])
        out = self.post([{"boxes": boxes[:n], "masks": masks[:n]}], [{"ori_img_size": [w, h]}], **self.kw)[0]
        blocks = []
        for b in out:
            poly = b.get("polygon_points")
            blocks.append(Block(label=b["label"], score=float(b["score"]),
                                bbox=[float(v) for v in b["coordinate"]], order=b.get("order"),
                                poly=[[float(p[0]), float(p[1])] for p in poly] if poly is not None and len(poly) >= 3 else None))
        fill_missing_order(blocks)
        return sorted(blocks, key=lambda b: b.order)


def _row_major_generic(items, get_bbox, min_overlap: float = 0.3) -> list:
    """Snowball-proof horizontal-row grouping: stacked (x-overlapping) blocks never share a row,
    and tall decorative sidebars (>2.8x height ratio) never swallow body blocks into one row."""
    if len(items) <= 1:
        return list(items)
    rows: list[list] = []
    for item in sorted(items, key=lambda x: (get_bbox(x)[1], get_bbox(x)[0])):
        x0, y0, x1, y1 = get_bbox(item)
        bh, bw = max(1.0, y1 - y0), max(1.0, x1 - x0)
        placed = False
        for r in rows:
            if any(
                max(0.0, min(x1, get_bbox(m)[2]) - max(x0, get_bbox(m)[0]))
                >= 0.30 * min(bw, max(1.0, get_bbox(m)[2] - get_bbox(m)[0]))
                for m in r
            ):
                continue
            ry0 = sum(get_bbox(m)[1] for m in r) / len(r)
            ry1 = sum(get_bbox(m)[3] for m in r) / len(r)
            rh = max(1.0, ry1 - ry0)
            if max(bh, rh) > 2.8 * min(bh, rh):
                continue
            ov = min(y1, ry1) - max(y0, ry0)
            if ov > 0 and ov >= min_overlap * min(bh, rh) and ov >= 0.25 * max(bh, rh):
                r.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])
    rows.sort(key=lambda r: sum(0.5 * (get_bbox(m)[1] + get_bbox(m)[3]) for m in r) / len(r))
    return [item for r in rows for item in sorted(r, key=lambda m: get_bbox(m)[0])]


def _fill_missing_order_impl(items, get_bbox, get_label, get_order, set_order) -> None:
    """Assign strictly monotonic, column-aware, row-major reading orders to unordered blocks (`order is None`)."""
    ordered = [x for x in items if get_order(x) is not None]
    unordered = [x for x in items if get_order(x) is None]
    if not unordered:
        return
    u_sorted = _row_major_generic(unordered, get_bbox, min_overlap=0.3)
    if not ordered:
        for k, u in enumerate(u_sorted, 1):
            set_order(u, float(k))
        return

    real = list(ordered)
    min_ord = min(float(get_order(b)) for b in real)
    min_y0 = min(get_bbox(b)[1] for b in real)
    max_y1 = max(get_bbox(b)[3] for b in real)

    top_items, bot_items, mid_items = [], [], []
    for u in u_sorted:
        ub = get_bbox(u)
        ul = get_label(u)
        if ub[3] <= min_y0 + 10.0 or (ul in _TOP_BAND_LABELS and ub[1] <= min_y0 + 20.0):
            top_items.append(u)
        elif ub[1] >= max_y1 - 10.0 or (ul in _BOT_BAND_LABELS and ub[3] >= max_y1 - 20.0):
            bot_items.append(u)
        else:
            mid_items.append(u)

    if top_items:
        step = min_ord / (len(top_items) + 1) if min_ord > 0 else 0.1
        start = 0.0 if min_ord > 0 else min_ord - step * (len(top_items) + 1)
        for idx, u in enumerate(top_items, 1):
            set_order(u, start + idx * step)
            ordered.append(u)

    for u in mid_items:
        ub = get_bbox(u)
        col_ord = [
            b for b in ordered
            if min(ub[2], get_bbox(b)[2]) - max(ub[0], get_bbox(b)[0]) > 0.0
        ]
        pool = col_ord if col_ord else ordered
        above = [float(get_order(b)) for b in pool if get_bbox(b)[1] <= ub[1]]
        if above:
            base = max(above)
            nxt = min((float(get_order(b)) for b in ordered if float(get_order(b)) > base), default=None)
            set_order(u, 0.5 * (base + nxt) if nxt is not None else base + 0.5)
        else:
            nxt = min(float(get_order(b)) for b in pool)
            prev = max((float(get_order(b)) for b in ordered if float(get_order(b)) < nxt), default=nxt - 1.0)
            set_order(u, 0.5 * (prev + nxt))
        ordered.append(u)

    cur_max = max(float(get_order(b)) for b in ordered)
    for idx, u in enumerate(bot_items, 1):
        set_order(u, cur_max + 0.5 * idx)
        ordered.append(u)


def fill_missing_order(blocks: list[Block]) -> None:
    """Give unordered blocks (headers, tables, figures, grid captions...) a clean row-major,
    column-aware reading order between the ordered blocks above and below them, with no ties."""
    _fill_missing_order_impl(
        blocks,
        get_bbox=lambda b: b.bbox,
        get_label=lambda b: b.label,
        get_order=lambda b: b.order,
        set_order=lambda b, v: setattr(b, "order", v),
    )


def fill_missing_order_dicts(blocks: list[dict]) -> None:
    """Same as `fill_missing_order` for pipeline block dicts (e.g. after adding synthetic orphan blocks)."""
    _fill_missing_order_impl(
        blocks,
        get_bbox=lambda b: b["bbox"],
        get_label=lambda b: b.get("label", "text"),
        get_order=lambda b: b.get("order"),
        set_order=lambda b, v: b.__setitem__("order", v),
    )
