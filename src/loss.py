import torch
import torch.nn.functional as F


def dice_loss(pred, target, smooth=1e-5):

    pred = F.softmax(pred, dim=1)

    target_onehot = F.one_hot(target, num_classes=4)
    target_onehot = target_onehot.permute(0, 4, 1, 2, 3).float()

    intersection = (pred * target_onehot).sum(dim=(2,3,4))
    union = pred.sum(dim=(2,3,4)) + target_onehot.sum(dim=(2,3,4))

    dice = (2 * intersection + smooth) / (union + smooth)

    return 1 - dice.mean()