"""Pure-python unit tests (no model weights needed)."""
import numpy as np

from aksonocr_lite.det import drop_mark_fragments, sorted_boxes
from aksonocr_lite._vendor.paddlex_layout import LayoutAnalysisProcess, compute_reading_order
from aksonocr_lite.layout import LABELS, Block, decode_outputs, fill_missing_order
from aksonocr_lite.orient import rotate
from aksonocr_lite.pipeline import assign_lines, block_markdown, filter_bad_lines, format_html_tables
from aksonocr_lite.table import grid_cells, grid_to_html


def q(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def test_sorted_boxes_row_then_column():
    out = sorted_boxes([q(200, 12, 300, 30), q(0, 10, 100, 30), q(0, 60, 100, 80)])
    assert [int(b[0][0]) for b in out] == [0, 200, 0]


def test_drop_mark_fragment_above_line():
    lines = [q(0, 100, 400, 130), q(0, 200, 400, 230), q(50, 92, 62, 100)]  # tiny box on top edge of line 1
    assert len(drop_mark_fragments(lines)) == 2


def test_fill_missing_order_no_ties():
    bs = [Block("text", 1, [0, 300, 10, 310], 1), Block("table", 1, [0, 10, 10, 20], None),
          Block("doc_title", 1, [0, 0, 10, 5], None)]
    fill_missing_order(bs)
    assert len({b.order for b in bs}) == 3
    assert sorted(bs, key=lambda b: b.order)[0].label == "doc_title"


def test_rotate_matches_pil_ccw():
    a = np.arange(6, dtype=np.uint8).reshape(2, 3, 1).repeat(3, 2)
    assert rotate(a, 90).shape[:2] == (3, 2)
    assert rotate(a, 90)[0, 0, 0] == a[0, 2, 0]  # top-right corner moves to top-left


def test_grid_cells_and_html_with_span():
    objs = [{"label": "table row", "score": .9, "bbox": [0, 0, 200, 20]},
            {"label": "table row", "score": .9, "bbox": [0, 20, 200, 40]},
            {"label": "table column", "score": .9, "bbox": [0, 0, 100, 40]},
            {"label": "table column", "score": .9, "bbox": [100, 0, 200, 40]},
            {"label": "table column header", "score": .9, "bbox": [0, 0, 200, 20]},
            {"label": "table spanning cell", "score": .9, "bbox": [0, 0, 200, 20]}]
    cells, score = grid_cells(objs)
    assert len(cells) == 3 and score > 0.8
    html = grid_to_html(cells, [{"text": "หัวตาราง", "bbox": [50, 2, 150, 18]},
                                {"text": "ก", "bbox": [10, 22, 40, 38]}, {"text": "1 < 2", "bbox": [110, 22, 150, 38]}])
    assert html == '<table><tr><th colspan="2">หัวตาราง</th></tr><tr><td>ก</td><td>1 &lt; 2</td></tr></table>'


def test_uncovered_lines_become_their_own_blocks():
    lines = [{"bbox": [10, 10, 50, 30]}, {"bbox": [10, 104, 90, 124]},                    # inside / touching the title
             {"bbox": [10, 200, 90, 220]}, {"bbox": [200, 200, 260, 220]}, {"bbox": [10, 230, 90, 250]},
             {"bbox": [10, 400, 90, 420]}]                                                 # below the table
    regions = [{"label": "paragraph_title", "bbox": [0, 0, 100, 100]}, {"label": "number", "bbox": [262, 200, 280, 220]}]
    new = assign_lines(lines, range(6), regions, [{"bbox": [0, 260, 300, 390]}])
    assert regions[0]["_lines"] == [0, 1] and regions[1]["_lines"] == []
    assert [b["_lines"] for b in new] == [[2, 3, 4], [5]]
    assert all(b["label"] == "text" and b["order"] is None for b in new)


def test_uncovered_lines_do_not_merge_across_a_block():
    lines = [{"bbox": [0, 0, 90, 20]}, {"bbox": [0, 45, 90, 65]}]
    new = assign_lines(lines, [0, 1], [], [{"bbox": [0, 24, 90, 40]}])
    assert [b["_lines"] for b in new] == [[0], [1]]


def test_filter_drops_tiny_nested_mark():
    lines = [{"text": f"บรรทัด {i}", "bbox": [0, 40 * i, 400, 40 * i + 30]} for i in range(5)]
    lines.append({"text": "่", "bbox": [30, 1, 36, 8]})
    assert len(filter_bad_lines(lines)) == 5


def test_markdown_rendering():
    assert block_markdown({"label": "paragraph_title", "score": 1}, "หัวข้อ", 1) == "## หัวข้อ"
    assert block_markdown({"label": "image", "score": .95}, "x", 1) == "<figure>\n</figure>"
    assert format_html_tables("<table><tr><td>a</td></tr></table>") == "<table>\n<tr>\n<td>a</td>\n</tr>\n</table>"


def _v4_outputs(quads, scores, order, label="text"):
    """Fake PP-DocLayoutV4 ONNX outputs: one query per quad, read in `order`."""
    n, q_ = len(quads), 300
    rows = np.array([[LABELS.index(label), s, *np.ravel(p)] for p, s in zip(quads, scores)], np.float32)
    rel, succ = np.full((1, q_, q_), -10, np.float32), np.full((1, q_, q_), -10, np.float32)
    for k, a in enumerate(order):
        for b in order[k + 1:]:
            rel[0, a, b] = 10
        if k + 1 < n:
            succ[0, a, order[k + 1]] = 10
    qi = np.zeros((1, q_), np.int64)
    qi[0, :n] = np.arange(n)
    return [rows, np.array([n], np.int32), qi, rel, succ, np.zeros((1, 5), np.float32)]


def test_v4_reading_order_follows_model_not_position():
    outs = _v4_outputs([q(0, 0, 90, 40), q(110, 0, 200, 40), q(0, 60, 90, 100)], [.9, .8, .7], [0, 2, 1])
    pred = decode_outputs(outs)
    assert compute_reading_order(pred["qi"], pred["rel_logits"], pred["roor_logits"]).tolist() == [0, 2, 1]
    post = LayoutAnalysisProcess(labels=LABELS, scale_size=[800, 800])
    out = post([pred], [{"ori_img_size": [200, 100]}], threshold=0.1, layout_nms=True, layout_merge_bboxes_mode="large",
               layout_shape_mode="auto", filter_overlap_boxes=True)[0]
    assert [[int(v) for v in b["coordinate"][:2]] for b in out] == [[0, 0], [0, 60], [110, 0]]


def test_v4_tilted_quad_becomes_enclosing_box():
    pred = decode_outputs(_v4_outputs([np.array([[10, 5], [90, 0], [95, 40], [15, 45]], np.float32)], [.9], [0]))
    assert pred["boxes"][0, 2:].tolist() == [10, 0, 95, 45]
