"""Vector DB khuôn mặt trên Qdrant.

Mỗi ảnh train = 1 điểm: vector ArcFace 512 chiều + payload {user_id, path}. Id điểm suy ra từ đường dẫn
và thời điểm sửa ảnh, nên train lại chỉ thêm ảnh mới/đã sửa và xoá điểm của ảnh đã bị xoá.

* Chạy native: Qdrant nhúng (lưu ở data/qdrant, không cần server).
* Docker Compose: Qdrant server (QDRANT_URL=http://qdrant:6333), có chỉ mục payload user_id.
"""
import uuid

import numpy as np
from qdrant_client import QdrantClient, models

DIM = 512
_NAMESPACE = uuid.UUID("6f1c2a52-6b57-4e3a-9a7e-3f0b1d4c8e21")


def point_id(rel_path, mtime):
    return str(uuid.uuid5(_NAMESPACE, f"{rel_path}|{mtime:.3f}"))


class FaceStore:
    def __init__(self, url="", path=None, collection="faces"):
        self.server = bool(url)
        self.client = QdrantClient(url=url, timeout=30) if url else QdrantClient(path=str(path) if path else ":memory:")
        self.collection = collection
        # Số ảnh gần nhất lấy về mỗi lần tra. Qdrant nhúng quét toàn bộ bằng numpy nên lấy nhiều gần như miễn phí
        # (1000 ảnh ~20 ms) nhưng lọc payload lại chậm; Qdrant server ngược lại (lọc theo chỉ mục ~6 ms).
        self.pool = 200 if self.server else 1000

    def ensure(self):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(
                size=DIM, distance=models.Distance.COSINE))
            if self.server:  # Qdrant nhúng không dùng chỉ mục payload
                self.client.create_payload_index(self.collection, "user_id", models.PayloadSchemaType.INTEGER)

    def count(self):
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count

    def _ids(self):
        ids, offset = set(), None
        while True:
            points, offset = self.client.scroll(self.collection, limit=4096, offset=offset,
                                                with_payload=False, with_vectors=False)
            ids.update(str(p.id) for p in points)
            if offset is None:
                return ids

    def sync(self, entries, batch=512):
        """entries = [(đường dẫn ảnh, mtime, user_id, vector)]: sau khi gọi, collection chứa đúng các ảnh này.

        Trả về (số điểm thêm, số điểm xoá).
        """
        self.ensure()
        want = {point_id(rel, mtime): (rel, uid, vec) for rel, mtime, uid, vec in entries}
        have = self._ids()
        add, stale = [k for k in want if k not in have], list(have - want.keys())
        for i in range(0, len(add), batch):
            chunk = add[i:i + batch]
            self.client.upsert(self.collection, wait=True, points=models.Batch(
                ids=chunk, vectors=[np.asarray(want[k][2], dtype=np.float32).tolist() for k in chunk],
                payloads=[{"user_id": int(want[k][1]), "path": want[k][0]} for k in chunk]))
        for i in range(0, len(stale), 2048):
            self.client.delete(self.collection, wait=True,
                               points_selector=models.PointIdsList(points=stale[i:i + 2048]))
        return len(add), len(stale)

    def _uid_filter(self, allowed=None, exclude=None, only=None):
        cond = lambda ids: models.FieldCondition(key="user_id", match=models.MatchAny(any=sorted(ids)))
        must = [cond(allowed)] if allowed is not None else []
        if only is not None:
            must.append(models.FieldCondition(key="user_id", match=models.MatchValue(value=int(only))))
        return models.Filter(must=must, must_not=[cond(exclude)] if exclude else None)

    def _nearest(self, query, allowed=None, exclude=None):
        """{user_id: [khoảng cách tăng dần]} của `pool` ảnh gần nhất (chỉ người trong allowed, bỏ exclude)."""
        flt = self._uid_filter(allowed, exclude) if exclude else None   # lần đầu không lọc: lọc sau cho nhanh
        hits = self.client.query_points(self.collection, query=query, limit=self.pool, query_filter=flt,
                                        with_payload=["user_id"]).points
        dists = {}
        for h in hits:                                   # Qdrant trả về theo độ giống giảm dần
            uid = int(h.payload["user_id"])
            if allowed is None or uid in allowed:
                dists.setdefault(uid, []).append(1 - h.score)
        return dists

    def match(self, vector, top_k=5, candidates=3, user_ids=None):
        """[(user_id, điểm)] xếp tăng dần; điểm = trung bình top_k khoảng cách (1 - cosine) nhỏ nhất
        tới ảnh của người đó. user_ids: chỉ xét các nhân viên này (bỏ người đã nghỉ).

        Ứng viên = những người có ảnh gần nhất trong nhóm `pool` ảnh. Điểm luôn tính trên top_k ảnh thật của
        từng ứng viên: ai có ít hơn top_k ảnh trong nhóm thì tra thêm riêng người đó. Nếu cả nhóm chỉ là ảnh
        của 1 người (người có nhiều ảnh), tra tiếp ngoài người đó để có người thứ 2 cho luật tỷ lệ.
        """
        query = np.asarray(vector, dtype=np.float32).tolist()
        allowed = None if user_ids is None else {int(u) for u in user_ids}
        dists = self._nearest(query, allowed)
        if len(dists) < 2:
            dists.update(self._nearest(query, allowed, exclude=set(dists)))
        scored = []
        for uid in sorted(dists, key=lambda u: dists[u][0])[:candidates]:
            d = dists[uid]
            if len(d) < top_k:
                d = [1 - h.score for h in self.client.query_points(
                    self.collection, query=query, limit=top_k, query_filter=self._uid_filter(only=uid)).points]
            scored.append((uid, float(np.mean(d[:top_k]))))
        return sorted(scored, key=lambda s: s[1])

    def close(self):
        self.client.close()
