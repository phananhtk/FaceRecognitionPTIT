# Kết quả so sánh pipeline (benchmark/compare.py, 2026-12-12T21:43:48)

Gallery 504 ảnh, probe 505 ảnh của 34 nhân viên; hiện trường 63 ảnh nhân viên + 3 ảnh người lạ; độ trễ trên 30 khung video.

| Pipeline | Phát hiện mặt | Top-1 | EER | TAR@FAR1% | TAR@FAR0,1% | ms/khung | Model (MB) | Hiện trường: NV đúng | Hiện trường: người lạ bị từ chối |
|---|---|---|---|---|---|---|---|---|---|
| Haar Cascade + LBPH | 95.2% | 90.2% | 12.7% | 79.0% | 71.2% | 5 | 0.9 | 0.0% (19/63) | 100.0% (3/3) |
| MTCNN + FaceNet (InceptionResNetV1-VGGFace2) | 99.9% | 100.0% | 0.4% | 99.8% | 99.6% | 97 | 108.6 | 100.0% (63/63) | 66.7% (3/3) |
| RetinaFace (ResNet-50) + ArcFace (R50) | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 345 | 270.7 | 100.0% (63/63) | 100.0% (3/3) |
| YOLOv8n-Face + ArcFace (R50) | 100.0% | 99.4% | 1.0% | 99.0% | 97.4% | 86 | 172.3 | 100.0% (63/63) | 100.0% (3/3) |
| SCRFD-10G + ArcFace (R50) | 95.7% | 100.0% | 0.0% | 100.0% | 100.0% | 158 | 182.4 | 100.0% (63/63) | 100.0% (3/3) |
| HOG + dlib ResNet-128 (baseline) | 95.6% | 99.8% | 1.2% | 98.8% | 96.3% | 278 | 30.2 | 100.0% (56/63) | 100.0% (3/3) |
