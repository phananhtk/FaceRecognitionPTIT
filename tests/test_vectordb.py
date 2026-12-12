"""Vector DB (Qdrant chế độ in-memory): đồng bộ ảnh train, tra cứu theo người, lọc nhân viên đang làm."""
import numpy as np
import pytest

import vectordb


def unit(v):
    return v / np.linalg.norm(v)


@pytest.fixture()
def people():
    rng = np.random.default_rng(0)
    centers = {1: unit(rng.normal(size=512)), 2: unit(rng.normal(size=512)), 3: unit(rng.normal(size=512))}
    entries = [(f"{uid}_p/{i}.jpg", 1.0, uid, unit(c + rng.normal(scale=0.03, size=512)))
               for uid, c in centers.items() for i in range(8)]
    return centers, entries


@pytest.fixture()
def store():
    s = vectordb.FaceStore(collection="test_faces")   # không url, không path -> Qdrant in-memory
    yield s
    s.close()


def test_sync_is_incremental(store, people):
    _, entries = people
    assert store.sync(entries) == (24, 0)
    assert store.count() == 24
    assert store.sync(entries) == (0, 0)                      # chạy lại: không đổi gì
    assert store.sync(entries[:-2]) == (0, 2)                 # xoá 2 ảnh khỏi thư mục
    changed = [(r, 2.0, u, v) if i == 0 else (r, t, u, v) for i, (r, t, u, v) in enumerate(entries[:-2])]
    assert store.sync(changed) == (1, 1)                      # ảnh bị sửa: điểm cũ thay bằng điểm mới
    assert store.count() == 22


def test_match_ranks_true_person_first(store, people):
    centers, entries = people
    store.sync(entries)
    ranked = store.match(centers[2], top_k=5, candidates=3)
    assert [uid for uid, _ in ranked][0] == 2
    assert ranked[0][1] < 0.3 < 0.8 < ranked[1][1]            # khoảng cách = 1 - cosine; người khác ~1.0
    assert ranked == sorted(ranked, key=lambda r: r[1])


def test_match_respects_active_members(store, people):
    centers, entries = people
    store.sync(entries)
    ranked = store.match(centers[2], user_ids=[1, 3])         # nhân viên 2 đã nghỉ
    assert 2 not in [uid for uid, _ in ranked]


def test_match_scores_are_exact_when_one_person_fills_the_pool(store, people):
    """Người có rất nhiều ảnh chiếm hết nhóm ảnh gần nhất: điểm người thứ 2 vẫn phải là top-k ảnh thật của họ,
    không bị ước lượng (nếu ước lượng thấp, luật tỷ lệ sẽ báo nhầm 'chưa chắc chắn')."""
    centers, entries = people
    store.sync(entries)
    expected = store.match(centers[2], top_k=5, candidates=3)
    store.pool = 3                                            # nhóm nhỏ hơn số ảnh của người 2
    got = store.match(centers[2], top_k=5, candidates=3)
    assert [uid for uid, _ in got[:2]] == [uid for uid, _ in expected[:2]]
    assert [d for _, d in got[:2]] == pytest.approx([d for _, d in expected[:2]])
    ranked = store.match(centers[2], top_k=5, candidates=3, user_ids=[1, 2])
    assert [uid for uid, _ in ranked] == [2, 1]
