import os
import torch
import nibabel as nib
import numpy as np
from torch.utils.data import Dataset


class BraTSDataset(Dataset):

    def __init__(self, data_dir):

        self.data_dir = data_dir

        # keep only valid patient folders
        self.patients = [
            p for p in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, p)) and not p.startswith(".")
        ]

        self.patients = sorted(self.patients)

    def __len__(self):
        return len(self.patients)

    def load_nifti(self, path):

        img = nib.load(path)
        return img.get_fdata().astype("float32")

    def normalize(self, x):

        x = (x - x.mean()) / (x.std() + 1e-8)
        return x

    def __getitem__(self, idx):

        patient = self.patients[idx]
        patient_path = os.path.join(self.data_dir, patient)

        flair = self.normalize(self.load_nifti(os.path.join(patient_path, f"{patient}_flair.nii")))
        t1 = self.normalize(self.load_nifti(os.path.join(patient_path, f"{patient}_t1.nii")))
        t1ce = self.normalize(self.load_nifti(os.path.join(patient_path, f"{patient}_t1ce.nii")))
        t2 = self.normalize(self.load_nifti(os.path.join(patient_path, f"{patient}_t2.nii")))

        seg = self.load_nifti(os.path.join(patient_path, f"{patient}_seg.nii"))

        image = np.stack([flair, t1, t1ce, t2], axis=0)

        image = torch.tensor(image).float()
        mask = torch.tensor(seg).long()

        return image, mask