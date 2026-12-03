"""Export the trained global model to ONNX for the lightweight (torch-free) screening app.

The graph returns (logits, final_conv features). The model head is avg-pool -> linear, so the
Grad-CAM weights for class k are fc.weight[k] / (H*W) and need no backward pass.

    python scripts/export_onnx.py checkpoints/global_final.pt checkpoints/global_final.onnx
"""
import sys

import numpy as np
import torch

from app.inference import Grader


class _WithFeatures(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        f = self.m.final_conv(self.m.stages(self.m.stem(x)))
        return self.m.head(f), f


def main(src="checkpoints/global_final.pt", dst="checkpoints/global_final.onnx"):
    g = Grader(src)
    assert not g.demo, f"checkpoint not found: {src}"
    net = _WithFeatures(g.model).eval()
    x = torch.randn(1, 3, g.size, g.size)
    torch.onnx.export(net, (x,), dst, input_names=["image"], output_names=["logits", "features"],
                      opset_version=17, dynamo=False)
    w = g.model.head.fc.weight.detach().numpy().astype(np.float32)
    np.save(dst.replace(".onnx", "_fc.npy"), w)
    print("wrote", dst)


if __name__ == "__main__":
    main(*sys.argv[1:])
