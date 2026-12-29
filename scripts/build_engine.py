#!/usr/bin/env python3
"""Depth Pro 2 as a TensorRT engine for the live loop: a static batch of unrelated views, input `x` (normalised RGB), output
`inv` (canonical inverse depth, float32; metric depth = f_px / (W * inv)). Run on the Jetson that will use it.

  build_engine.py MODEL OUT.engine [--batch 18] [--size 448 288]     MODEL: b, l, h, ...

Exported under FP16 autocast into a strongly typed network, so TensorRT keeps PyTorch's per-layer precisions. Its own FP16
mode gave silently wrong depth (B: 25% median error), and L gave NaNs even with its norm layers pinned to float32. The result is checked against float32 PyTorch.
"""

import argparse
import time
import types
from pathlib import Path

import tensorrt as trt
import torch
from depth_pro_2 import create_model_and_transforms


def per_image(self, block, tokens, rope):
    """Cross-frame block run on each image alone: the rig's views are not frames of one video."""
    n = self.num_prefix_tokens
    return torch.cat([tokens[:, :n], block(tokens, rope=rope)[:, n:]], dim=1)


def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
    """scaled_dot_product_attention with the softmax in float32. The exporter writes it in FP16, unlike PyTorch's kernels."""
    assert attn_mask is None and not is_causal and scale is None
    s = q.shape[-1] ** -0.25
    w = (q * s) @ (k * s).transpose(-2, -1)
    return w.float().softmax(-1).to(v.dtype) @ v


class Net(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        model.encoder.cross_frame_attention = types.MethodType(per_image, model.encoder)
        self.m = model

    def forward(self, x):
        m = self.m
        with torch.autocast("cuda", dtype=torch.float16, cache_enabled=False, enabled=self.fp16):
            feats, grid = m.encoder.encode(x)
            y = m.head(m.decoder(m.encoder.reassemble_tokens(feats, grid)).float())[:, 0]
        return y.float() + 0.0  # + 0.0: keeps the cast as the graph's output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--batch", type=int, default=18)
    ap.add_argument("--size", type=int, nargs=2, default=(448, 288), help="W H, multiples of 32")
    ap.add_argument("--images", help=".npy of RGB uint8 (N,H,W,3) to check on; default: noise")
    a = ap.parse_args()
    model, _ = create_model_and_transforms("depthpro2-" + a.model)
    model.precision = torch.float32
    net = Net(model).eval().requires_grad_(False).cuda()
    (w, h), mean, std = a.size, torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    if a.images:
        import cv2
        import numpy as np
        rgb = np.stack([cv2.resize(i, (w, h), interpolation=cv2.INTER_AREA) for i in np.load(a.images)[:a.batch]])
        x = torch.from_numpy(rgb).float() / 255
    else:
        x = torch.rand(a.batch, h, w, 3)
    x = ((x - mean) / std).permute(0, 3, 1, 2).contiguous().cuda()
    onnx = str(Path(a.out).with_suffix(".onnx"))
    with torch.no_grad():
        net.fp16 = False
        ref = net(x)
        net.fp16 = True
        torch.nn.functional.scaled_dot_product_attention = attention
        torch.onnx.export(net, (x,), onnx, opset_version=17, input_names=["x"], output_names=["inv"], dynamo=False)
    del net, model
    torch.cuda.empty_cache()

    log, t = trt.Logger(trt.Logger.ERROR), time.time()
    builder = trt.Builder(log)
    network = builder.create_network(int(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)))
    parser = trt.OnnxParser(network, log)
    assert parser.parse_from_file(onnx), [str(parser.get_error(i)) for i in range(parser.num_errors)]
    config = builder.create_builder_config()
    config.builder_optimization_level = 1  # B: 260 s to build; the default level took 770 s
    engine = builder.build_serialized_network(network, config)
    Path(a.out).write_bytes(engine)

    ctx = trt.Runtime(log).deserialize_cuda_engine(bytes(engine)).create_execution_context()
    y, ms = torch.empty_like(ref), []
    ctx.set_tensor_address("x", x.data_ptr())
    ctx.set_tensor_address("inv", y.data_ptr())
    for _ in range(15):
        torch.cuda.synchronize()
        s = time.time()
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        ms.append((time.time() - s) * 1e3)
    err = ((y - ref).abs() / ref.abs().clamp(min=1e-3)).flatten()
    print(f"ENGINE {a.out}: built in {time.time() - t:.0f} s, {sorted(ms)[7]:.0f} ms, median error {err.median():.4f}, "
          f"non-finite {(~y.isfinite()).float().mean():.4f}")
    assert y.isfinite().all() and err.median() < 0.02, "engine output does not match PyTorch"


if __name__ == "__main__":
    main()
