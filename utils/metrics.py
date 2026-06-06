# metrics.py
import torch
import numpy as np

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

def masked_mse(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = (labels != null_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = (preds - labels)**2
    return torch.mean(loss * mask)

def masked_rmse(preds, labels, null_val=np.nan):
    return torch.sqrt(masked_mse(preds=preds, labels=labels, null_val=null_val))

def masked_mae(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = (labels != null_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(preds - labels) * mask
    return torch.mean(loss)

def masked_mape(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = (labels != null_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    
    # 终极修复：使用 < 1e-4 来判定，防止由于 float32 精度导致的 0.000000001 逃过拦截而产生 NaN
    safe_labels = torch.where(torch.abs(labels) < 1e-4, torch.ones_like(labels), labels)
    loss = torch.abs(preds - labels) / safe_labels * mask
    return torch.mean(torch.where(torch.isnan(loss), torch.zeros_like(loss), loss))

def masked_idmape(preds, labels, null_val=np.nan):
    y_true = labels.flatten()
    y_pred = preds.flatten()
    mask = (y_true != null_val)
    # IDMAPE 业务指标: SUM(|y_pred - y_true|) / SUM(|y_true|)
    return torch.abs(y_pred[mask] - y_true[mask]).sum() / torch.abs(y_true[mask]).sum()

def calculate_all_metrics(pred, real, null_val=0.0):
    """返回统一的四个指标字典"""
    return {
        "MAE": masked_mae(pred, real, null_val).item(),
        "RMSE": masked_rmse(pred, real, null_val).item(),
        "MAPE": masked_mape(pred, real, null_val).item(),
        "IDMAPE": masked_idmape(pred, real, null_val).item()
    }