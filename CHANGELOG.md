# Changelog

## 1.1.0

- Layout analysis and reading order now use PP-DocLayoutV4 (`layout_v4.onnx`) instead of PP-DocLayoutV3.
- Text lines outside every layout block become their own `text` blocks, placed by position, instead of joining the
  nearest block. Same idea as the orphan blocks proposed by @pramoth in #2.
- `Config.layout_threshold` default is now 0.3 (was 0.1), PaddleX's setting for PP-DocLayoutV4.
- With `AKSONOCR_WEIGHTS`, the folder must contain `layout_v4.onnx`; `layout.onnx` is only used by 1.0.

## 1.0.0

- First release.
