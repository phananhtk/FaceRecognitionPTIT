"""Luật kết luận danh tính (face.decide): ngưỡng khoảng cách + tỷ lệ với người thứ 2."""
import face


def test_known_person_far_ahead_of_second():
    assert face.decide([(35, 0.20), (45, 0.80)], threshold=0.55, ratio=0.8) == (35, 0.20)


def test_stranger_above_threshold():
    uid, dist = face.decide([(35, 0.70), (45, 0.85)], threshold=0.55, ratio=0.8)
    assert uid is None and dist == 0.70


def test_two_people_too_close_is_unsure():
    uid, _ = face.decide([(35, 0.30), (200, 0.33)], threshold=0.55, ratio=0.8)
    assert uid == face.UNSURE


def test_single_enrolled_person():
    assert face.decide([(35, 0.25)], threshold=0.55, ratio=0.8) == (35, 0.25)


def test_empty_index():
    assert face.decide([], threshold=0.55, ratio=0.8) == (None, 1.0)
