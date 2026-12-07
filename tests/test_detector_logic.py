"""Tests for RealVehicleDetector post-processing, using a fake YOLO model
(no weights download needed)."""
import sys
import types

import numpy as np
import pytest

pytest.importorskip("cv2")


class _Arr:
    def __init__(self, v): self.v = np.array(v, dtype=float)
    def cpu(self): return self
    def numpy(self): return self.v


class _Box:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = [_Arr(xyxy)]
        self.conf = [_Arr(conf)]
        self.cls = [_Arr(cls)]


class _Result:
    def __init__(self, boxes): self.boxes = boxes


@pytest.fixture
def make_detector(monkeypatch):
    def factory(boxes):
        fake = types.ModuleType("ultralytics")

        class YOLO:
            def __init__(self, path): pass
            def __call__(self, image, conf=0.25, verbose=False, **kwargs):
                return [_Result([_Box(*b) for b in boxes])]

        fake.YOLO = YOLO
        monkeypatch.setitem(sys.modules, "ultralytics", fake)
        monkeypatch.delitem(sys.modules, "real_detector", raising=False)
        import real_detector
        return real_detector.RealVehicleDetector()
    return factory


IMG = np.zeros((480, 640, 3), np.uint8)


def test_rider_on_bicycle_is_hidden(make_detector):
    det = make_detector([
        ([100, 100, 200, 300], 0.9, 1),   # bicycle
        ([110, 80, 190, 280], 0.8, 0),    # person on it (heavy overlap)
    ])
    names = [d['class_name'] for d in det.detect(IMG)]
    assert names == ['Bicycle']


def test_pedestrian_next_to_bicycle_is_kept(make_detector):
    det = make_detector([
        ([100, 100, 200, 300], 0.9, 1),   # bicycle
        ([195, 90, 260, 300], 0.8, 0),    # pedestrian barely touching it
    ])
    names = sorted(d['class_name'] for d in det.detect(IMG))
    assert names == ['Bicycle', 'Person']


def test_predict_top_class_is_highest_confidence_vehicle(make_detector):
    det = make_detector([
        ([0, 0, 50, 50], 0.95, 0),        # person (not a vehicle)
        ([100, 100, 200, 200], 0.6, 2),   # car
        ([300, 100, 400, 200], 0.8, 7),   # truck
    ])
    result = det.predict(IMG)
    assert result['top_class']['class_name'] == 'Truck'
    assert result['top_class']['class_id'] == 7
    assert [p['class_name'] for p in result['predictions']] == ['Truck', 'Car']
    assert result['vehicle_type'] == 'land'


def test_predict_without_vehicles_has_no_top_class(make_detector):
    det = make_detector([([0, 0, 50, 50], 0.95, 0)])   # only a person
    result = det.predict(IMG)
    assert result['top_class'] is None
    assert result['predictions'] == []


def test_non_vehicle_coco_classes_are_ignored(make_detector):
    det = make_detector([([0, 0, 50, 50], 0.9, 24)])   # 24 = backpack in COCO
    assert det.detect(IMG) == []


def test_nested_boxes_of_same_class_are_merged():
    from real_detector import RealVehicleDetector
    dets = [
        {'bbox': [100, 100, 200, 200], 'class_name': 'Bicycle', 'confidence': 0.4},
        {'bbox': [110, 110, 150, 190], 'class_name': 'Bicycle', 'confidence': 0.3},  # inside the first
        {'bbox': [110, 110, 150, 190], 'class_name': 'Person', 'confidence': 0.3},   # other class: kept
        {'bbox': [300, 300, 400, 400], 'class_name': 'Bicycle', 'confidence': 0.2},  # elsewhere: kept
    ]
    kept = RealVehicleDetector._drop_nested(dets)
    assert [(d['class_name'], d['confidence']) for d in kept] == [
        ('Bicycle', 0.4), ('Person', 0.3), ('Bicycle', 0.2)]
