# Brain Tumor Detection System

This project provides a complete PyTorch and Streamlit workflow for brain tumor segmentation and classification from MRI images. It uses:

- U-Net for tumor segmentation
- A CNN classifier for tumor type prediction
- Streamlit for the web interface
- nibabel for `.nii` / `.nii.gz` MRI files
- CUDA automatically when available

## Project Structure

```text
brain_tumor_segmentation_and_classify/
|-- dataset/
|   |-- brats2021/
|   `-- classification/
|-- models/
|   |-- segmentation_model.pth
|   `-- classification_model.pth
|-- common/
|   `-- data_utils.py
|-- segmentation/
|   `-- unet.py
|-- classification/
|   `-- cnn_model.py
|-- training/
|   |-- train_segmentation.py
|   `-- train_classifier.py
|-- inference/
|   `-- predict.py
|-- frontend/
|   `-- app.py
|-- requirements.txt
`-- README.md
```

## Dataset Layout

### Segmentation dataset

The segmentation script is built for the BraTS directory structure already present in this workspace:

```text
dataset/brats2021/
`-- BraTS2021_00000/
    |-- BraTS2021_00000_flair.nii
    |-- BraTS2021_00000_t1.nii
    |-- BraTS2021_00000_t1ce.nii
    |-- BraTS2021_00000_t2.nii
    `-- BraTS2021_00000_seg.nii
```

The training pipeline uses 2D axial slices resized to `240x240` and learns a binary tumor mask from the selected modality. By default it uses `flair`.

### Classification dataset

BraTS 2021 supports segmentation well, but it does **not** provide the four labels required for this classifier (`Glioma`, `Meningioma`, `Pituitary`, `No Tumor`). For the classification model, place a labeled MRI dataset in this layout:

```text
dataset/classification/
|-- glioma/
|-- meningioma/
|-- pituitary/
`-- no_tumor/
```

Each folder may contain `.nii`, `.nii.gz`, `.png`, `.jpg`, or `.jpeg` MRI images.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train the Segmentation Model

```bash
python training/train_segmentation.py --data-dir dataset/brats2021 --batch-size 2 --epochs 20
```

Output:

```text
models/segmentation_model.pth
```

## Train the Classification Model

```bash
python training/train_classifier.py --data-dir dataset/classification --batch-size 2 --epochs 20
```

Output:

```text
models/classification_model.pth
```

## Run Inference from the Command Line

```bash
python inference/predict.py path\to\mri_image.nii.gz
```

## Run the Streamlit Web Application

```bash
streamlit run frontend/app.py
```

## Streamlit Features

- Upload MRI image or `.nii.gz` volume
- Show original MRI slice
- Show tumor segmentation mask
- Show segmented tumor overlay
- Show tumor classification result
- Show confidence score

## Training Defaults

- Image size: `240x240`
- Batch size: `2`
- Optimizer: `Adam`
- Epochs: `20`
- GPU: enabled automatically with CUDA when available

## Notes

- The Streamlit app loads model checkpoints from `models/` and does not retrain on startup.
- The inference pipeline selects the slice with the strongest predicted tumor region when a 3D MRI volume is uploaded.
- If you want to train on a different modality, pass `--modality t1`, `--modality t1ce`, or `--modality t2` to `training/train_segmentation.py`.
