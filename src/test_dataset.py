print("Starting dataset test...")

from dataset_loader import BraTSDataset

dataset = BraTSDataset("dataset/brats2021")

print("Dataset size:", len(dataset))

image, mask = dataset[0]

print("Image shape:", image.shape)
print("Mask shape:", mask.shape)