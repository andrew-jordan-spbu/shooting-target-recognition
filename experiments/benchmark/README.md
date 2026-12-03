# Замеры скорости (`shooting_recognition/benchmark.py`)

Каждый JSON — вывод `benchmark.py --json`: окружение (устройство, версии), модель (архитектура, параметры, SHA-256),
медиана, p95 и среднее для каждого этапа.

| Файл | Где | Модель | Фото | Калибровка |
| --- | --- | --- | --- | --- |
| `mac_mps_yolov8m_bat_20230517_101641.json` | MacBook Pro M4 Pro, MPS | YOLOv8m | BAT test, 640×640, 5 пробоин | `black_ellipse` |
| `mac_mps_rtdetr-l_bat_20230517_101641.json` | то же | RT-DETR-L | то же | `black_ellipse` |
| `mac_mps_yolov8m_target.json` | то же | YOLOv8m | `target.jpg`, 416×416 | `black_ellipse` |
| `mac_mps_yolov8m_bat_20230311_123032_rings.json` | то же | YOLOv8m | BAT test, яблоко не найдено | `rings` (запасной) |
| `ct_cuda_yolov8m_bat_20230517_101641.json` | CT 153, Docker, RTX 5060 Ti 16 ГБ, CUDA 13.2 | YOLOv8m | BAT test, 640×640 | `black_ellipse` |
| `ct_cuda_rtdetr-l_bat_20230517_101641.json` | то же | RT-DETR-L | то же | `black_ellipse` |
| `ct_cuda_yolov8m_target.json` | то же | YOLOv8m | `target.jpg`, 416×416 | `black_ellipse` |

Сводка (фото BAT 640×640, медиана по 100 запускам):

| Где | Модель | Фото, мс | Полный цикл, мс | Кадров/с | Калибровка, мс |
| --- | --- | --- | --- | --- | --- |
| Мак, MPS | YOLOv8m | 21,3 | 23,3 | 47 | 30,9 |
| Мак, MPS | RT-DETR-L | 43,9 | 46,1 | 23 | 31,0 |
| CT 153, CUDA | YOLOv8m | 8,9 | 11,6 | 112 | 36,3 |
| CT 153, CUDA | RT-DETR-L | 15,9 | 18,6 | 63 | 36,3 |

Калибровка считается на CPU (в CT 153 — 4 ядра LXC), поэтому на CUDA она не быстрее.

Повторить:

```bash
cd shooting_recognition
./venv/bin/python benchmark.py --image <фото> [--model <веса>] --json out.json
```
