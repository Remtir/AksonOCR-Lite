"""Pure-python unit tests (no model weights needed)."""
import numpy as np

from aksonocr_lite.det import drop_mark_fragments, sorted_boxes
from aksonocr_lite.layout import Block, fill_missing_order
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


def test_assign_lines_nearest_fallback():
    lines = [{"bbox": [10, 10, 50, 20]}, {"bbox": [500, 500, 520, 510]}]
    regions = [{"label": "text", "bbox": [0, 0, 100, 100]}]
    assign_lines(lines, [0, 1], regions)
    assert regions[0]["_lines"] == [0, 1]


def test_filter_drops_tiny_nested_mark():
    lines = [{"text": f"บรรทัด {i}", "bbox": [0, 40 * i, 400, 40 * i + 30]} for i in range(5)]
    lines.append({"text": "่", "bbox": [30, 1, 36, 8]})
    assert len(filter_bad_lines(lines)) == 5


def test_markdown_rendering():
    assert block_markdown({"label": "paragraph_title", "score": 1}, "หัวข้อ", 1) == "## หัวข้อ"
    assert block_markdown({"label": "image", "score": .95}, "x", 1) == "<figure>\n</figure>"
    assert format_html_tables("<table><tr><td>a</td></tr></table>") == "<table>\n<tr>\n<td>a</td>\n</tr>\n</table>"


def test_drop_mark_fragments_absorbs_diacritics_and_protects_dense_lines():
    parent = q(150, 420, 1100, 500)
    asc = q(570, 380, 690, 440)
    desc = q(800, 480, 845, 525)
    next_line = q(150, 560, 430, 640)
    res = drop_mark_fragments([parent, asc, desc, next_line])
    assert len(res) == 2
    assert float(res[0][:, 1].min()) < 400.0
    assert float(res[0][:, 1].max()) > 515.0

    # Dense ID-card layout: adjacent normal-height lines must never be absorbed into a tall header
    dense = [q(55, 88, 844, 209), q(430, 51, 791, 105), q(385, 181, 621, 232), q(322, 268, 669, 334)]
    assert len(drop_mark_fragments(dense)) == 4


def test_fill_missing_order_grid_row_major_and_headers():
    grid_bs = [
        Block("header", 0.9, [547, 133, 726, 208], None),
        Block("header", 0.9, [139, 168, 462, 207], None),
        Block("header", 0.9, [882, 177, 1137, 206], None),
        Block("text", 0.95, [140, 300, 1100, 500], 1.0),
        Block("vision_footnote", 0.9, [1118, 1108, 1305, 1165], None),
        Block("vision_footnote", 0.9, [369, 1105, 585, 1161], None),
        Block("vision_footnote", 0.9, [718, 1114, 951, 1173], None),
    ]
    fill_missing_order(grid_bs)
    ordered = sorted(grid_bs, key=lambda b: b.order)
    assert [int(b.bbox[0]) for b in ordered[:3]] == [139, 547, 882]
    assert ordered[3].label == "text"
    assert [int(b.bbox[0]) for b in ordered[4:]] == [369, 718, 1118]


def test_orphan_blocks_not_absorbed_by_headers():
    from aksonocr_lite.layout import fill_missing_order_dicts

    regions = [
        {"label": "header", "bbox": [140, 150, 460, 205], "score": 0.9, "order": 0.25},
        {"label": "header", "bbox": [540, 130, 725, 208], "score": 0.9, "order": 0.50},
    ]
    lines = [
        {"bbox": [150, 170, 450, 200], "text": "เล่ม ๑๔๓"},
        {"bbox": [560, 140, 710, 175], "text": "หน้า ๕๙"},
        {"bbox": [220, 400, 1050, 435], "text": "๓. สำนักงานใหญ่"},
        {"bbox": [220, 460, 1050, 495], "text": "๔. คณะกรรมการ"},
    ]
    orph = assign_lines(lines, [0, 1, 2, 3], regions, create_orphan_blocks=True)
    assert len(orph) == 1 and orph[0]["_lines"] == [2, 3]
    all_blocks = regions + orph
    fill_missing_order_dicts(all_blocks)
    assert sorted(all_blocks, key=lambda b: b["order"])[-1] is orph[0]


def test_sort_block_lines_tilted_photo_and_multicolumn_guard():
    from aksonocr_lite.pipeline import sort_block_lines

    # Slightly tilted phone photo: stacked lines overlapping in axis-aligned y stay top-to-bottom
    tilted = [
        {"bbox": [45, 50, 680, 160], "text": "บรรทัดที่หนึ่ง"},
        {"bbox": [110, 95, 675, 205], "text": "บรรทัดที่สอง"},
        {"bbox": [35, 145, 670, 255], "text": "บรรทัดที่สาม"},
    ]
    assert sort_block_lines([0, 1, 2], tilted) == [0, 1, 2]

    # High-DPI same-row segments with 10px y jitter stay left-to-right
    same_row = [
        {"bbox": [1056, 316, 1411, 376], "text": "เจียดทอง"},
        {"bbox": [1469, 314, 1805, 374], "text": "พานทอง"},
    ]
    assert sort_block_lines([0, 1], same_row) == [0, 1]

    # Multi-column prose diagram splits column-by-column; label/amount budget rows stay row-by-row
    diagram = [
        {"bbox": [100, 100 + i * 70, 420, 150 + i * 70], "text": f"หัวข้อย่อยด้านซ้ายบรรทัดที่ {i}"} for i in range(4)
    ] + [
        {"bbox": [700, 115 + i * 85, 1080, 165 + i * 85], "text": f"คำอธิบายคอลัมน์ด้านขวาบรรทัดที่ {i}"} for i in range(5)
    ]
    assert sort_block_lines(list(range(9)), diagram, split_columns=True) == [0, 1, 2, 3, 4, 5, 6, 7, 8]

    budget_kv = [
        {"bbox": [120, 200 + i * 45, 650, 232 + i * 45], "text": f"รายการงบประมาณที่ {i}"} for i in range(4)
    ] + [
        {"bbox": [1010, 204 + i * 45, 1155, 234 + i * 45], "text": f"{i + 1},000,000 บาท"} for i in range(4)
    ]
    assert sort_block_lines(list(range(8)), budget_kv, split_columns=True) == [0, 4, 1, 5, 2, 6, 3, 7]


def test_page_orientation_skips_tiny_snippets():
    from aksonocr_lite.orient import PageOrientation

    ori = PageOrientation.__new__(PageOrientation)
    assert ori(np.full((86, 108, 3), 255, dtype=np.uint8)) == 0
    assert ori(np.full((180, 900, 3), 255, dtype=np.uint8)) == 0
