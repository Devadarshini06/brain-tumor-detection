import os
import nibabel as nib

data_dir = "dataset/brats2021"

print("Checking dataset folder...")
print("Exists:", os.path.exists(data_dir))

# ignore files like .DS_Store
patients = [p for p in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, p))]

patients = sorted(patients)

print("Total patients:", len(patients))

patient = patients[0]
patient_path = os.path.join(data_dir, patient)

print("Sample patient:", patient)
print("Files:", os.listdir(patient_path))

flair_path = os.path.join(patient_path, f"{patient}_flair.nii")
t1_path = os.path.join(patient_path, f"{patient}_t1.nii")
t1ce_path = os.path.join(patient_path, f"{patient}_t1ce.nii")
t2_path = os.path.join(patient_path, f"{patient}_t2.nii")
seg_path = os.path.join(patient_path, f"{patient}_seg.nii")

print("\nLoading FLAIR MRI...")

img = nib.load(flair_path)

print("Image shape:", img.get_fdata().shape)