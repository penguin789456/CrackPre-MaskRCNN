"""把已驗證過的 models/model.ts 直接轉成 ONNX，不需要 detectron2。

export_slim_model.py 要在有 detectron2 的匯出環境（conda + C++ Build Tools）
才跑得動。model.ts 本身就是同一次 tracing 的產物，而且已驗證跟 detectron2
逐位元相同，所以從它轉 ONNX 等價、又只需要部署端就有的 torch + torchvision。

    python tools\\convert_ts_to_onnx.py                 # 寫到 models\\model.onnx
    python tools\\convert_ts_to_onnx.py --out x.onnx

轉完會拿一張真實影像比對 TorchScript 與 ONNX 的輸出，誤差超標直接報錯。
這只是冒煙測試；上線前一定要再跑跨解析度的回歸：

    python tools\\compare_backends.py
"""

from __future__ import annotations

# --- bootstrap: 讓散裝的後端模組（core/）可以被 import ---
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "core"))
# --- end bootstrap ---

import argparse
import os

import numpy as np

import crack_engine as ce
import paths

ce._preload_vc_runtime()        # 要在 torch 之前，理由見該函式
import torch  # noqa: E402
import torchvision  # noqa: E402,F401  註冊 torchvision::nms / roi_align 與其 ONNX symbolic

ONNX_OPSET = 16


def sample_tensor(image_path=None):
    import cv2

    bgr = cv2.imread(image_path) if image_path else None
    if bgr is None:
        for root, _, files in os.walk(paths.DATA_RAW):
            for name in sorted(files):
                if name.lower().endswith((".jpg", ".png")):
                    bgr = cv2.imread(os.path.join(root, name))
                    if bgr is not None:
                        print(f"[convert] 樣本影像 {os.path.join(root, name)}")
                        break
            if bgr is not None:
                break
    if bgr is None:
        raise SystemExit("data/raw 底下找不到影像，用 --sample 指定一張")
    resized, _, _ = ce.resize_shortest_edge(bgr)
    return torch.from_numpy(ce.to_chw_float(resized))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ts", default=ce.TS_PATH)
    parser.add_argument("--out", default=ce.ONNX_PATH)
    parser.add_argument("--sample", default=None)
    args = parser.parse_args()

    names = ce._load_manifest()["outputs"]
    model = torch.jit.load(args.ts, map_location="cpu").eval()
    image = sample_tensor(args.sample)

    with torch.no_grad():
        torch.onnx.export(
            model,
            (image,),
            args.out,
            opset_version=ONNX_OPSET,
            input_names=["image"],
            output_names=names,
            # 影像尺寸會隨來源改變，H/W 必須是 dynamic
            dynamic_axes={"image": {1: "height", 2: "width"}},
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"[convert] 已寫出 {args.out} ({os.path.getsize(args.out) / 1e6:.0f} MB)")

    with torch.no_grad():
        ref = [t.numpy() for t in model(image)]

    import onnxruntime as ort

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": image.numpy()})
    bi, si = names.index("pred_boxes"), names.index("scores")
    if ref[bi].shape != out[bi].shape:
        raise SystemExit(f"[convert] 偵測數不同：ts={ref[bi].shape[0]} onnx={out[bi].shape[0]}")
    if ref[bi].shape[0]:
        box_err = float(np.abs(ref[bi] - out[bi]).max())
        score_err = float(np.abs(ref[si] - out[si]).max())
        print(f"[convert] 樣本比對：{ref[bi].shape[0]} 個偵測，"
              f"box 最大誤差 {box_err:.4f} px、score 最大誤差 {score_err:.5f}")
        if box_err > 1.0 or score_err > 1e-3:
            raise SystemExit("[convert] 誤差超出容忍範圍")
    else:
        print("[convert] 樣本圖兩邊都是 0 個偵測（只代表流程可跑）")


if __name__ == "__main__":
    main()
