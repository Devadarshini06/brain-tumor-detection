import torch
from torch.utils.data import DataLoader

from dataset_loader import BraTSDataset
from model import UNet3D
from loss import dice_loss


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


dataset = BraTSDataset("dataset/brats2021")
print("Total patients:", len(dataset))


loader = DataLoader(dataset, batch_size=1, shuffle=True)


model = UNet3D().to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)


epochs = 5


for epoch in range(epochs):

    print("\nEpoch:", epoch + 1)

    total_loss = 0

    for i, (image, mask) in enumerate(loader):

        print("Processing batch:", i)

        image = image.to(device)
        mask = mask.to(device)

        pred = model(image)

        loss = dice_loss(pred, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    print("Average Loss:", avg_loss)


torch.save(model.state_dict(), "models/unet3d_brain_tumor.pth")

print("\nModel saved to models/unet3d_brain_tumor.pth")