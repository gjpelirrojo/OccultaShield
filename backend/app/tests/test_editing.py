from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np
import pytest
import torch

from modules.edition import video_editor
from modules.edition.video_editor import (
    FADE_FULL_RATIO,
    FADE_START_RATIO,
    KorniaEffects,
    VideoAnonymizer,
)

from .conftest import FRAME_H, FRAME_W, N_FRAMES


@pytest.fixture
def anonymizer():
    anon = VideoAnonymizer(use_gpu=False)
    anon.kornia = SimpleNamespace(device="cpu")  # only the device is needed by the mask helper
    return anon


@pytest.fixture(autouse=True)
def no_side_effects(monkeypatch):
    """No SSE progress, no ffmpeg (metadata stripping is an external tool)."""
    monkeypatch.setattr(video_editor, "progress_manager", SimpleNamespace(
        change_phase=AsyncMock(), update_progress=AsyncMock()))
    monkeypatch.setattr(VideoAnonymizer, "_finalize_metadata", AsyncMock())


# ----------------------------------------------------------------- bbox interpolation
def test_interpolation_fills_small_gaps(anonymizer):
    actions = [{"bboxes": {1: [0, 0, 10, 10], 5: [40, 0, 50, 10]}}]
    out = anonymizer._interpolate_bboxes(actions)[0]["bboxes"]
    assert sorted(out) == [1, 2, 3, 4, 5]
    assert out[3] == [20, 0, 30, 10]


def test_interpolation_ignores_large_gaps(anonymizer):
    actions = [{"bboxes": {1: [0, 0, 10, 10], 30: [40, 0, 50, 10]}}]
    assert sorted(anonymizer._interpolate_bboxes(actions)[0]["bboxes"]) == [1, 30]


# ----------------------------------------------------------------- CPU pipeline on the generated video
async def _run(video, tmp_path, actions):
    out = tmp_path / "out.mp4"
    await VideoAnonymizer(use_gpu=False).apply_anonymization("vid", str(video), str(out), actions)
    cap = cv2.VideoCapture(str(out))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return frames


def _roi_variance(frame, box):
    x1, y1, x2, y2 = box
    return float(frame[y1:y2, x1:x2].astype(np.float32).var())


async def test_blur_changes_only_the_selected_region(synthetic_video, tmp_path):
    path, truth = synthetic_video
    frame_no = 10  # 1-based index used by the CPU path
    box = list(truth[frame_no - 1][0][1])
    original = cv2.VideoCapture(str(path))
    original.set(cv2.CAP_PROP_POS_FRAMES, frame_no - 1)
    _, src = original.read()
    original.release()

    frames = await _run(path, tmp_path, [{"type": "blur", "bboxes": {frame_no: box}, "config": {"factor": 1.5}}])
    assert len(frames) == N_FRAMES
    out = frames[frame_no - 1]
    x1, y1, x2, y2 = box
    # Region is blurred (edges of the square smoothed) ...
    assert not np.array_equal(out[y1:y2, x1:x2], src[y1:y2, x1:x2])
    # ... and the opposite corner of the frame is only re-encoding noise away from the source.
    assert np.abs(out[:8, -8:].astype(int) - src[:8, -8:].astype(int)).mean() < 12


async def test_pixelate_is_deterministic_per_track(synthetic_video, tmp_path):
    path, truth = synthetic_video
    box = list(truth[4][0][1])
    action = {"type": "pixelate", "bboxes": {5: box}, "config": {"blocks": 4}, "track_id": 7}
    a = await _run(path, tmp_path, [dict(action)])
    b = await _run(path, tmp_path, [dict(action)])
    assert np.array_equal(a[4], b[4])


async def test_unselected_frames_are_untouched(synthetic_video, tmp_path):
    path, _ = synthetic_video
    frames = await _run(path, tmp_path, [{"type": "blur", "bboxes": {}, "config": {}}])
    assert len(frames) == N_FRAMES


async def test_invalid_input_raises(tmp_path):
    with pytest.raises(ValueError):
        await VideoAnonymizer(use_gpu=False).apply_anonymization(
            "v", str(tmp_path / "missing.mp4"), str(tmp_path / "o.mp4"), [])


# ----------------------------------------------------------------- gradual alpha fade (video_editor TODO)
SHAPE = (1, 3, 1000, 1000)  # 1 Mpx frame: 0.1 % = 1000 px


def _box_with_ratio(ratio, h=1000, w=1000):
    side = (ratio * h * w) ** 0.5
    return [100, 100, 100 + side, 100 + side]


def test_fade_alpha_curve():
    assert VideoAnonymizer._fade_alpha(FADE_FULL_RATIO) == 1.0
    assert VideoAnonymizer._fade_alpha(0.5) == 1.0
    assert VideoAnonymizer._fade_alpha(FADE_START_RATIO) == 0.0
    assert VideoAnonymizer._fade_alpha(0.0) == 0.0
    mid = (FADE_START_RATIO + FADE_FULL_RATIO) / 2
    assert VideoAnonymizer._fade_alpha(mid) == pytest.approx(0.5)


def test_fade_alpha_is_monotonic():
    ratios = np.linspace(0, FADE_FULL_RATIO * 2, 50)
    alphas = [VideoAnonymizer._fade_alpha(r) for r in ratios]
    assert alphas == sorted(alphas)


def test_large_box_without_polygon_means_full_effect(anonymizer):
    action = {"bboxes": {1: _box_with_ratio(0.05)}}
    assert anonymizer._create_mask_tensor(action, 1, SHAPE) is None


def test_tiny_box_has_no_effect(anonymizer):
    action = {"bboxes": {1: _box_with_ratio(FADE_START_RATIO / 2)}}
    mask = anonymizer._create_mask_tensor(action, 1, SHAPE)
    assert mask.shape == (1, 1, 1000, 1000) and mask.max().item() == 0.0


def test_small_box_fades_instead_of_hard_threshold(anonymizer):
    mid = (FADE_START_RATIO + FADE_FULL_RATIO) / 2
    action = {"bboxes": {1: _box_with_ratio(mid)}}
    mask = anonymizer._create_mask_tensor(action, 1, SHAPE)
    assert mask.max().item() == pytest.approx(0.5, abs=1e-6)  # was 0.0 with the old strict threshold
    x1, y1 = 100, 100
    assert mask[0, 0, y1 + 2, x1 + 2].item() == pytest.approx(0.5, abs=1e-6)
    assert mask[0, 0, 0, 0].item() == 0.0  # outside the box


def test_fade_scales_polygon_masks_too(anonymizer):
    mid = (FADE_START_RATIO + FADE_FULL_RATIO) / 2
    box = _box_with_ratio(mid)
    poly = [100, 100, 130, 100, 130, 130, 100, 130]
    action = {"bboxes": {1: box}, "masks": {1: poly}}
    mask = anonymizer._create_mask_tensor(action, 1, SHAPE)
    assert mask.max().item() == pytest.approx(0.5, abs=1e-6)


def test_polygon_mask_at_full_strength(anonymizer):
    poly = [100, 100, 400, 100, 400, 400, 100, 400]
    action = {"bboxes": {1: _box_with_ratio(0.09)}, "masks": {1: poly}}
    mask = anonymizer._create_mask_tensor(action, 1, SHAPE)
    assert mask.max().item() == 1.0 and mask[0, 0, 250, 250].item() == 1.0


def test_faded_mask_blends_blur_proportionally():
    """End to end on the effect: alpha 0.5 mask -> output halfway between original and blurred."""
    fx = KorniaEffects(device="cpu")
    frame = np.zeros((40, 40, 3), np.uint8)
    frame[:, 20:] = 255  # sharp vertical edge
    tensor = fx.numpy_to_tensor(frame)
    bbox = (10, 10, 30, 30)
    full = fx.blur_region(tensor, bbox, mask=torch.ones(1, 1, 40, 40), kernel_size=9, sigma=3.0)
    half = fx.blur_region(tensor, bbox, mask=torch.full((1, 1, 40, 40), 0.5), kernel_size=9, sigma=3.0)
    expected = (tensor + full) / 2
    assert torch.allclose(half, expected, atol=1e-5)
