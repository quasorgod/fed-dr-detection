"""The torch-free ONNX grader must match the PyTorch grader (grade, probabilities, heatmap)."""
import os

import cv2
import numpy as np
import pytest

from tests.test_app import _fundus

PT, OX = "checkpoints/global_final.pt", "checkpoints/global_final.onnx"
pytestmark = pytest.mark.skipif(not (os.path.exists(PT) and os.path.exists(OX)),
                                reason="needs the trained checkpoint and its ONNX export")


def test_onnx_matches_torch():
    pytest.importorskip("onnxruntime")
    from app.inference import Grader
    from app.onnx_grader import OnnxGrader
    img = cv2.imdecode(np.frombuffer(_fundus(), np.uint8), 1)[..., ::-1].copy()
    a, b = Grader(PT).grade(img), OnnxGrader(OX).grade(img)
    assert a["grade"] == b["grade"]
    assert np.allclose(a["probs"], b["probs"], atol=1e-3)
    assert np.abs(a["_cam"] - b["_cam"]).max() < 1e-3
