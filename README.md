# Campus Seat Occupancy Detection

WQF7006 Computer Vision and Image Processing, Group 4.

Detects **empty** and **occupied** seats in classrooms and computer labs using YOLO, with a small web app that reads a video file or RTSP camera.

## Project files

| File | Purpose |
| --- | --- |
| `train_seats.py` | Cleans the data split, then trains and tests YOLOv8n and YOLO11n |
| `app.py` | Streamlit web app showing detections and seat counts |
| `models/best.pt` | Trained YOLOv8n model |
| `requirements.txt` | Python packages needed |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the web app

Put a video named `test_video.mp4` in the project folder, then run:

```bash
streamlit run app.py
```

To use an RTSP camera instead:

```bash
CAMERA_URL="rtsp://..." streamlit run app.py
```

Never commit a camera password.

## Train the models

```bash
python3 train_seats.py /path/to/occupancy_preprocessed.zip
```

The dataset is not included in this repository.

Settings: 640 px images, batch size 16, up to 50 epochs, early stopping (patience 10), a checkpoint every epoch, seed 0. Trained on an Apple M5 MacBook.

## Results

Test set of 351 images:

| Model | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| YOLOv8n | 0.834 | 0.813 | 0.865 | 0.489 |
| YOLO11n | 0.829 | 0.804 | 0.870 | 0.472 |

The two models perform about equally. YOLOv8n is the provisional choice.

## Limitations

- Small and distant seats are sometimes missed.
- Some visible seats in the dataset have no label.
- The test set contains repeated versions of some scenes.
- Each model was trained only once.
- The app has not been tested with a live camera.

## Responsible use

Get permission before filming people, and do not store footage you do not need. The system detects seats and does not identify anyone.

## Acknowledgements

Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), licensed under AGPL-3.0.
