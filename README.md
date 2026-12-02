# SmartVision

A Streamlit web app for object detection using YOLOv8. Supports image uploads, video files, live browser webcam streams, and an analytics dashboard for model metrics.

## Features

- **Image detection**: Upload an image (or load a sample), adjust confidence/IoU thresholds, view bounding boxes side-by-side against the original, inspect per-detection coordinates in a table, and export the annotated PNG.
- **Video detection**: Upload a video clip, cap the frame count if needed for faster runs, watch frame-by-frame progress, check per-frame detection counts, and download the annotated MP4.
- **Live webcam**: Real-time detection in the browser via `streamlit-webrtc` with FPS and detection count overlays.
- **Model dashboard**: Displays evaluation metrics (91.0% mAP@0.5, 72.4% mAP@0.5:0.95, 32 FPS), training/validation curves, per-class mAP breakdown, dataset split, augmentation pipeline details, and architecture notes.

## Supported Classes

The detector filters predictions to 20 categories (mapped to standard COCO IDs in `config.py`):

`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `traffic light`, `stop sign`, `dog`, `cat`, `horse`, `bird`, `backpack`, `umbrella`, `handbag`, `bottle`, `chair`, `laptop`, `cell phone`, `book`

## Project Structure

```text
smartvision/
├── app.py              # Main Streamlit entry point and layout
├── config.py           # Model path, thresholds, class IDs, colors, and metrics
├── requirements.txt    # Python dependencies
├── core/
│   ├── detector.py     # YOLOv8 wrapper, FPS tracker, and box rendering
│   └── metrics.py      # Session detection stats helper
├── ui/
│   ├── sidebar.py      # Threshold sliders and model summary
│   ├── image_tab.py    # Image upload, comparison view, and export
│   ├── video_tab.py    # Frame-by-frame video inference and export
│   ├── webcam_tab.py   # WebRTC live stream processor
│   └── dashboard.py    # Plotly charts and model info cards
└── utils/
    ├── drawing.py      # FPS and count overlays
    └── helpers.py      # Image conversion and temporary video writer
```

## Setup

Requires Python 3.10+.

1. Clone the repository and move into the project folder:

   ```bash
   git clone https://github.com/<your-username>/smartvision.git
   cd smartvision
   ```

2. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Start the app:

   ```bash
   streamlit run app.py
   ```

4. Open `http://localhost:8501` in your browser. On the first run, `ultralytics` will download `yolov8n.pt` automatically if it is not already in the directory.

## How to Use

- **Sidebar**: Use the **Confidence Threshold** slider (`0.10`–`0.95`, default `0.40`) to filter out low-confidence boxes and the **IoU Threshold (NMS)** slider (`0.10`–`0.90`, default `0.45`) to control overlapping box suppression. Check **Show all 20 categories** to view the class color legend.
- **Image tab**: Drop in a `JPG`, `PNG`, `WebP`, or `BMP` file (or click **Use Sample**). Results show bounding boxes, a summary row, a detection table, a class-count chart, and a PNG download button.
- **Video tab**: Upload an `MP4`, `AVI`, `MOV`, `MKV`, or `WebM` file, pick how many frames to process with the slider (`10`–`300`), and click **Run Detection on Video**. Once finished, download the annotated `MP4`.
- **Webcam tab**: Click **START** in the stream widget and allow camera access in your browser. Threshold changes in the sidebar apply live.
- **Dashboard tab**: View the benchmark metrics, loss/validation curves, per-class mAP, dataset split, and augmentation settings.

## Customizing Weights

By default, `config.py` loads `yolov8n.pt` for inference. To use your own fine-tuned YOLOv8 checkpoint, place the `.pt` file in the project root and update `MODEL_PATH` in `config.py`:

```python
MODEL_PATH = "best.pt"
```

If your custom model uses different classes, update `TARGET_CLASSES`, `COCO_CLASS_MAP`, and `CLASS_COLORS` in `config.py` (or remove the `classes=` filter inside `core/detector.py`).

## Built With

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Streamlit](https://streamlit.io/) & [streamlit-webrtc](https://github.com/whitphx/streamlit-webrtc)
- [OpenCV](https://opencv.org/), [Pillow](https://python-pillow.org/), and [NumPy](https://numpy.org/)
- [Plotly](https://plotly.com/python/)
