## Setup

Tested with Python 3.12 on Windows 11, CPU only.

```
pip install -r requirements.txt
```

## Data

The datasets are not included because of their size.

1. Download the 10 GB sample of HaGRIDv2 (512 px) from [Hugging Face](https://huggingface.co/datasets/testdummyvt/hagRIDv2_512px_10GB) as a zip and save it as `hagridv2_10gb.zip` in the project folder.
2. Download the official HaGRIDv2 annotations with keypoints, linked from the [HaGRID repository](https://github.com/hukenovs/hagrid) ([annotations.zip](https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip)), and extract it into `annotations_v2/`, so that `annotations_v2/annotations/train/one.json` exists.

The trained models are included in `models/`, so `live.py` runs without the data.

## Running

Run from the project folder, in this order:
`prepare_data.py` 
`train_keypoints.py`
`train_cnn.py`
`compare.py`
`robustness.py`
`dexterity.py`
`live.py`

`chords.py` plays all chords without the camera

### Live prototype

```
python live.py                 # k-NN
python live.py --model mlp
python live.py --model cnn
```

Press 1–9 to declare the gesture being made; after one second, every frame is scored against it. Press 0 to stop scoring and q or Esc to quit. A chord plays once a gesture has been held for 0.3 s. The first run downloads MediaPipe's hand landmarker model into `models/`.

## Results

`results/` contains the outputs used in the report
