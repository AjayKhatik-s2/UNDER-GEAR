"""Real GPU tests. They run only on a CUDA machine with UNDERGEAR_CHECKPOINT set.

    UNDERGEAR_CHECKPOINT=/mnt/undergear/weights/weights_wheel.pt pytest tests/test_gpu.py -m gpu -v
"""
import os

import numpy as np
import pytest
import torch

from undergear_pipeline_2.config.schema import DetectorCfg

from .synthetic import make_config

CKPT = os.environ.get("UNDERGEAR_CHECKPOINT")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not (CKPT and torch.cuda.is_available()),
                                                  reason="needs CUDA and UNDERGEAR_CHECKPOINT")]


def detector(**kw):
    from undergear_pipeline_2.detection.rfdetr_detector import RFDETRDetector

    return RFDETRDetector(DetectorCfg(**{**make_config().detector.model_dump(), "device": "cuda", **kw}), CKPT)


def images(n):
    rng = np.random.default_rng(0)
    return [(i, rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)) for i in range(n)]


def test_checkpoint_loads_completely_on_gpu():
    d = detector()
    assert d.device.startswith("cuda") and d.describe()["variant"].startswith("RFDETR")


@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_batches_return_one_result_per_image(precision):
    d = detector(precision=precision, batch_size=4)
    assert len(d.predict(images(6))) == 6


def test_batching_does_not_change_detections():
    d = detector(batch_size=4, score_floor=0.05)
    imgs = images(4)
    together, single = d.predict(imgs), [d.predict([x])[0] for x in imgs]
    for a, b in zip(together, single):
        strong = [x for x in a if x.conf > 0.1]
        assert all(any(y.class_id == x.class_id and abs(x.conf - y.conf) < 0.02 for y in b) for x in strong)
