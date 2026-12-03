# Замеры скорости (`shooting_recognition/benchmark.py`)

Каждый JSON — вывод `benchmark.py --json`: окружение (устройство, версии), модель (архитектура, параметры, SHA-256),
медиана, p95 и среднее для каждого этапа.

| Файл | Где | Модель | Фото | Калибровка |
| --- | --- | --- | --- | --- |
| `mac_mps_yolov8m_bat_20230517_101641.json` | MacBook Pro M4 Pro, MPS | YOLOv8m | BAT test, 640×640, 5 пробоин | `black_ellipse` |
| `mac_mps_rtdetr-l_bat_20230517_101641.json` | то же | RT-DETR-L | то же | `black_ellipse` |
| `mac_mps_yolov8m_target.json` | то же | YOLOv8m | `target.jpg`, 416×416 | `black_ellipse` |
| `mac_mps_yolov8m_bat_20230311_123032_rings.json` | то же | YOLOv8m | BAT test, яблоко не найдено | `rings` (запасной) |

Замер в CT 153 (CUDA, RTX 5060 Ti) по новому скрипту ещё не сделан: в момент работы контейнер был недоступен из сети Мака.

Повторить:

```bash
cd shooting_recognition
./venv/bin/python benchmark.py --image <фото> [--model <веса>] --json out.json
```
