import cv2
import pytest

from modules.detection.models import BoundingBox
from modules.detection.tracker import ObjectTracker

from .conftest import FRAME_H, FRAME_W, N_FRAMES, box_at


def bb(box, frame=0, conf=0.9):
    return BoundingBox(*box, conf, frame)


def test_synthetic_video_roundtrip(synthetic_video):
    path, truth = synthetic_video
    cap = cv2.VideoCapture(str(path))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape[:2] == (FRAME_H, FRAME_W)
        n += 1
    cap.release()
    assert n == N_FRAMES == len(truth)


def test_ids_stay_stable_over_the_whole_video(synthetic_video):
    _, truth = synthetic_video
    tracker = ObjectTracker(iou_threshold=0.3)
    ids_by_row = {0: set(), 1: set()}  # row 0 = top square, row 1 = bottom square

    for frame_idx, dets in truth.items():
        out = tracker.update([(cls, bb(b, frame_idx)) for cls, b in dets], frame_idx)
        assert len(out) == 2
        for tid, cls, box in out:
            assert cls == "person"
            row = 0 if box.y1 < FRAME_H / 2 else 1
            ids_by_row[row].add(tid)

    assert len(ids_by_row[0]) == 1 and len(ids_by_row[1]) == 1
    assert ids_by_row[0] != ids_by_row[1]
    assert tracker.next_id == 3  # exactly two tracks were ever created


def test_new_object_gets_new_id():
    tracker = ObjectTracker()
    first = box_at(0, 5, 10)
    tracker.update([("person", bb(first))], 0)
    out = tracker.update([("person", bb(box_at(1, 5, 10), 1)), ("person", bb((100, 80, 130, 110), 1))], 1)
    assert sorted(tid for tid, _, _ in out) == [1, 2]


def test_track_survives_missed_detections():
    tracker = ObjectTracker(max_age=10)
    tracker.update([("person", bb(box_at(0, 5, 10)))], 0)
    for f in (1, 2, 3):  # detector misses the person for 3 frames
        out = tracker.update([], f)
        assert [tid for tid, _, _ in out] == [1]  # still reported (last known bbox)
    out = tracker.update([("person", bb(box_at(4, 5, 10), 4))], 4)
    assert [tid for tid, _, _ in out] == [1]  # re-associated, no new ID


def test_track_expires_after_max_age():
    tracker = ObjectTracker(max_age=2)
    tracker.update([("person", bb(box_at(0, 5, 10)))], 0)
    out = []
    for f in range(1, 6):
        out = tracker.update([], f)
    assert out == [] and tracker.tracks == {}


def test_far_jump_is_not_matched():
    tracker = ObjectTracker(iou_threshold=0.3)
    tracker.update([("person", bb((5, 10, 35, 40)))], 0)
    out = tracker.update([("person", bb((100, 80, 130, 110), 1))], 1)
    assert {tid for tid, _, _ in out} == {1, 2}  # old track kept (lost), new one created


def test_classes_are_not_mixed():
    tracker = ObjectTracker()
    tracker.update([("person", bb((5, 10, 35, 40)))], 0)
    out = tracker.update([("face", bb((5, 10, 35, 40), 1))], 1)
    types_by_id = {tid: cls for tid, cls, _ in out}
    assert types_by_id == {1: "person", 2: "face"}


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ((0, 0, 10, 10), (0, 0, 10, 10), 1.0),
        ((0, 0, 10, 10), (20, 20, 30, 30), 0.0),
        ((0, 0, 10, 10), (5, 0, 15, 10), 50 / 150),
    ],
)
def test_iou(a, b, expected):
    assert ObjectTracker()._calculate_iou(bb(a), bb(b)) == pytest.approx(expected)
