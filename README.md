# Campus seat occupancy detection (WQF7006, Group 4)

Detects empty and occupied seats with YOLO.

## Setup

    pip install -r requirements.txt

## Train

    python3 train_seats.py /path/to/occupancy_preprocessed.zip

The dataset is not included in this repository.

## Run the web app

    CAMERA_URL="rtsp://..." streamlit run app.py

Without CAMERA_URL the app reads test_video.mp4. Never commit camera passwords.

## Test results (351 images, 640 px, 50 epochs)

| Model | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| YOLOv8n | 0.834 | 0.813 | 0.865 | 0.489 |
| YOLO11n | 0.829 | 0.804 | 0.870 | 0.472 |

`models/best.pt` is the YOLOv8n model.

## Acknowledgements

Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), licensed AGPL-3.0.
