# Plant Detection

This project uses Ultralytics YOLOv8 and Pl@ntNet-300K to identify plant species. The dataset conversion script assigns one bounding box covering the entire image, which supports whole-image species recognition. Training a model to localize plants requires real bounding-box annotations.

## Setup

Open PowerShell in the project root. The project was verified with Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Prepare the Dataset and Train

Download the [Pl@ntNet-300K dataset](https://doi.org/10.5281/zenodo.4726653). Place the `train`, `val`, and `test` folders and `plantnet300K_species_names.json` inside `plantnet_300K`. Each split should contain subfolders named by species ID. If the folders are named `images_train`, `images_val`, and `images_test` after extraction, remove the `images_` prefix.

If you already have `plantnet300K_yolo/data.yaml` and its corresponding dataset, start with the training command. The `make_small_dataset.py` script rebuilds any existing `plantnet_300K_small` folder.

```powershell
.\.venv\Scripts\python.exe make_small_dataset.py
.\.venv\Scripts\python.exe prepare_dataset.py
.\.venv\Scripts\python.exe train.py --device cpu
```

If `yolov8n.pt` is missing, Ultralytics attempts to download the base weights. With a CUDA-enabled PyTorch installation, use `--device 0` to select the first GPU. By default, the trained weights are saved to `runs/detect/plantnet300K_detect/weights/best.pt`. Use `--name` to give a new run its own directory and preserve previous results.

## Run Inference

Replace the example path with your own image. Predictions are saved to `runs/detect/predict` by default.

```powershell
.\.venv\Scripts\python.exe predict.py --source "path\to\image.jpg" --device cpu
```

Use `--model` to select a different weights file. The repository includes sample images, model weights, and training outputs. The dataset download and preparation instructions above describe how to recreate the training data locally.
