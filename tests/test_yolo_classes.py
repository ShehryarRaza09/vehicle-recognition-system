"""COCO class-id mapping used by models/yolo_detector.py."""
import sys
import types

import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")


def test_vehicle_classes_match_coco(monkeypatch):
    fake = types.ModuleType("ultralytics")
    fake.YOLO = lambda path: object()
    monkeypatch.setitem(sys.modules, "ultralytics", fake)
    from models.yolo_detector import VehicleDetector

    d = VehicleDetector()
    assert d.vehicle_classes == {1: 'Bicycle', 2: 'Car', 3: 'Motorcycle', 4: 'Airplane',
                                 5: 'Bus', 6: 'Train', 7: 'Truck', 8: 'Boat'}
