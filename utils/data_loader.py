import os

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader as PyTorchDataLoader


class DataLoaderWrapper:
    def __init__(self, xs, ys, xadj, yadj, batch_size, shuffle=True):
        self.dataset = STGDataset(xs, ys, xadj, yadj)
        self.batch_size = batch_size
        self.shuffle_flag = shuffle
        self.loader = PyTorchDataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle_flag,
            num_workers=0,
            pin_memory=True,
            drop_last=False,
        )

    def shuffle(self):
        pass

    def get_iterator(self):
        def _wrapper():
            for x, y, xadj, yadj in self.loader:
                yield x, y, xadj, yadj

        return _wrapper()


class STGDataset(Dataset):
    def __init__(self, xs, ys, xadj, yadj):
        self.xs = xs if torch.is_tensor(xs) else torch.tensor(xs).float()
        self.ys = ys if torch.is_tensor(ys) else torch.tensor(ys).float()
        self.xadj = xadj if torch.is_tensor(xadj) else torch.tensor(xadj).float()
        self.yadj = yadj if torch.is_tensor(yadj) else torch.tensor(yadj).float()

    def __len__(self):
        return len(self.xs)

    def __getitem__(self, index):
        return self.xs[index], self.ys[index], self.xadj[index], self.yadj[index]


class StandardScaler:
    def __init__(self, mean, std, device):
        self.mean = mean
        self.std = std
        self.device = device

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        if not torch.is_tensor(self.mean):
            self.mean = torch.tensor(self.mean, dtype=torch.float32, device=self.device)
        if not torch.is_tensor(self.std):
            self.std = torch.tensor(self.std, dtype=torch.float32, device=self.device)
        return data * self.std + self.mean


def binary(x, bits):
    mask_val = 2 ** torch.arange(bits).to(x.device, x.dtype)
    return x.unsqueeze(-1).bitwise_and(mask_val).ne(0).byte()


def mask(a):
    shape = a.shape
    a_2d = a.reshape(a.shape[0], -1)
    j = np.arange(a_2d.shape[1])
    b_2d = np.where(a_2d == 0, 2 * j, 1 + 2 * j)
    return b_2d.reshape(shape).astype(int)


def load_dataset(dataset_dir, batch_size, valid_batch_size=None, test_batch_size=None, device="cpu"):
    data = {}
    for category in ["train", "val", "test"]:
        cat_data = np.load(os.path.join(dataset_dir, category + ".npz"))
        data["x_" + category] = cat_data["x"]
        data["y_" + category] = cat_data["y"]
        data["xadj_" + category] = cat_data["x_adj"]
        data["yadj_" + category] = cat_data["y_adj"]

    num_node = data["x_train"].shape[2]
    mean_train = data["x_train"][..., 0].reshape(-1, num_node).mean(axis=0)
    std_train = data["x_train"][..., 0].reshape(-1, num_node).std(axis=0)
    scaler = StandardScaler(mean=mean_train, std=std_train, device=device)

    for category in ["train", "val", "test"]:
        data["x_" + category][..., 0] = scaler.transform(data["x_" + category][..., 0])

        rounded_counts = np.round(data["x_" + category][:, :, :, 0]).astype("int")
        temp_binary = binary(torch.tensor(rounded_counts).transpose(1, 2), 32).numpy()
        temp_mask = mask(temp_binary)

        final_x = np.concatenate((data["x_" + category], temp_mask.swapaxes(1, 2)), axis=3)
        data["x_" + category] = torch.tensor(final_x).float()
        data["y_" + category] = torch.tensor(data["y_" + category]).float()
        data["xadj_" + category] = torch.tensor(data["xadj_" + category]).float()
        data["yadj_" + category] = torch.tensor(data["yadj_" + category]).float()

    data["train_loader"] = DataLoaderWrapper(
        data["x_train"], data["y_train"], data["xadj_train"], data["yadj_train"], batch_size
    )
    data["val_loader"] = DataLoaderWrapper(
        data["x_val"], data["y_val"], data["xadj_val"], data["yadj_val"], valid_batch_size, shuffle=False
    )
    data["test_loader"] = DataLoaderWrapper(
        data["x_test"], data["y_test"], data["xadj_test"], data["yadj_test"], test_batch_size, shuffle=False
    )

    data["scaler"] = scaler
    return data


def masked_mse(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask_m = ~torch.isnan(labels)
    else:
        mask_m = labels != null_val
    mask_m = mask_m.float()
    mask_m /= torch.mean(mask_m)
    mask_m = torch.where(torch.isnan(mask_m), torch.zeros_like(mask_m), mask_m)
    loss = (preds - labels) ** 2
    return torch.mean(loss * mask_m)


def masked_rmse(preds, labels, null_val=np.nan):
    return torch.sqrt(masked_mse(preds=preds, labels=labels, null_val=null_val))


def masked_mae(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask_m = ~torch.isnan(labels)
    else:
        mask_m = labels != null_val
    mask_m = mask_m.float()
    mask_m /= torch.mean(mask_m)
    mask_m = torch.where(torch.isnan(mask_m), torch.zeros_like(mask_m), mask_m)
    loss = torch.abs(preds - labels) * mask_m
    return torch.mean(loss)


def masked_mape(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask_m = ~torch.isnan(labels)
    else:
        mask_m = labels != null_val
    mask_m = mask_m.float()
    mask_m /= torch.mean(mask_m)
    mask_m = torch.where(torch.isnan(mask_m), torch.zeros_like(mask_m), mask_m)

    safe_labels = torch.where(labels == 0, torch.ones_like(labels), labels)
    loss = torch.abs(preds - labels) / safe_labels * mask_m
    return torch.mean(torch.where(torch.isnan(loss), torch.zeros_like(loss), loss))


def masked_idmape(preds, labels, null_val=np.nan):
    y_true = labels.flatten()
    y_pred = preds.flatten()
    mask_m = y_true != null_val
    return torch.abs(y_pred[mask_m] - y_true[mask_m]).sum() / torch.abs(y_true[mask_m]).sum()


def metric(pred, real):
    mae = masked_mae(pred, real, 0.0).item()
    mape = masked_mape(pred, real, 0.0).item()
    rmse = masked_rmse(pred, real, 0.0).item()
    idmape = masked_idmape(pred, real, 0.0).item()
    return mae, mape, rmse, idmape
