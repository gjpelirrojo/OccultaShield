"""Shared fixtures. Heavy models (YOLO, Gemma, Neo4j) are never loaded in tests."""
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

# Make `modules`, `services`, `config`... importable (the app uses top-level imports).
APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def _stub(name: str, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


class _FakeGraphDB:
    """Stand-in for modules.verification.graph_db.GraphDB (no Neo4j / embeddings)."""

    def connect(self):
        return self

    def hybrid_search(self, query, detected_objects, k=5):
        return []


# The verification package __init__ builds a ParallelProcessor, which imports the Gemma and
# Neo4j clients. Replace the heavy leaf modules so importing the consensus logic stays cheap.
_stub("modules.verification.graph_db", GraphDB=_FakeGraphDB)
_stub("modules.verification.graph_client", GraphClient=type("GraphClient", (), {}))
_stub("modules.verification.gemma_client", GemmaClient=type("GemmaClient", (), {}))

FRAME_W, FRAME_H, N_FRAMES, FPS = 160, 120, 30, 10


def box_at(frame_idx: int, x0: int, y0: int, step: int = 3, size: int = 30):
    """Ground-truth box that moves `step` px/frame to the right."""
    x = x0 + frame_idx * step
    return (x, y0, x + size, y0 + size)


@pytest.fixture(scope="session")
def synthetic_video(tmp_path_factory):
    """Tiny generated video: two coloured squares moving at different heights.

    Returns (path, truth) where truth[frame_idx] = [(label, (x1, y1, x2, y2)), ...] (0-based).
    This replaces the YOLO detector: tests feed the ground-truth boxes to the tracker.
    """
    path = tmp_path_factory.mktemp("video") / "synthetic.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (FRAME_W, FRAME_H))
    assert writer.isOpened(), "OpenCV cannot write mp4v in this environment"
    truth = {}
    rng = np.random.default_rng(0)
    for i in range(N_FRAMES):
        frame = rng.integers(0, 40, (FRAME_H, FRAME_W, 3), dtype=np.uint8)
        a, b = box_at(i, 5, 10), box_at(i, 5, 70)
        cv2.rectangle(frame, a[:2], a[2:], (0, 0, 255), -1)
        cv2.rectangle(frame, b[:2], b[2:], (0, 255, 0), -1)
        truth[i] = [("person", a), ("person", b)]
        writer.write(frame)
    writer.release()
    return path, truth
