# train.py
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

import utils.data_loader as data_loader
from models.fresco import FReSCo
from utils.metrics import masked_mae, masked_mape


def generate_gpu_batches(x, y, x_adj, batch_size, shuffle=True):
    num_samples = x.size(0)
    indices = torch.randperm(num_samples, device=x.device) if shuffle else torch.arange(num_samples, device=x.device)
    for start_idx in range(0, num_samples, batch_size):
        idx = indices[start_idx : min(start_idx + batch_size, num_samples)]
        yield x[idx], y[idx], x_adj[idx]


def configure_torch():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(description="FReSCo native training orchestrator")

    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--data", type=str, default="data/TH", help="Dataset directory")
    parser.add_argument("--save_dir", type=str, default="./models/checkpoints/", help="Checkpoint directory")
    parser.add_argument("--expid", type=str, default="FReSCo_Main", help="Experiment id")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    parser.add_argument("--num_nodes", type=int, default=82)
    parser.add_argument("--dyn_dim", type=int, default=11)
    parser.add_argument("--seq_x", type=int, default=14)
    parser.add_argument("--seq_y", type=int, default=7)
    parser.add_argument("--nhid", type=int, default=32)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--k", type=int, default=32)

    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--alpha", type=float, default=10000.0)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--print_every", type=int, default=999999)

    args = parser.parse_args()
    configure_torch()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    os.makedirs(args.save_dir, exist_ok=True)
    best_model_path = os.path.join(args.save_dir, f"{args.expid}_seed{args.seed}.pth")

    print(f"========== Starting Training: {args.expid} (Seed: {args.seed}) ==========", flush=True)
    print(f"Device: {device}", flush=True)
    print(
        f"Config: embedding_dim={args.embedding_dim}, k={args.k}, nhid={args.nhid}, "
        f"alpha={args.alpha}, batch_size={args.batch_size}",
        flush=True,
    )

    static_adj_path = os.path.join(args.data, "static_adj.npy")
    if not os.path.exists(static_adj_path):
        static_adj_path = os.path.join(args.data, "dtw_weighted_TH_adj.npy")
    supports = [torch.tensor(np.load(static_adj_path), dtype=torch.float32, device=device)]

    dataloader = data_loader.load_dataset(args.data, args.batch_size, args.batch_size, args.batch_size, device)
    scaler = dataloader["scaler"]

    print("Loading train/validation tensors into GPU memory...", flush=True)
    x_train_gpu = dataloader["x_train"].to(device).transpose(1, 3)
    y_train_gpu = dataloader["y_train"].to(device).transpose(1, 3)[:, 0, :, :]
    xadj_train_gpu = dataloader["xadj_train"].to(device)

    x_val_gpu = dataloader["x_val"].to(device).transpose(1, 3)
    y_val_gpu = dataloader["y_val"].to(device).transpose(1, 3)[:, 0, :, :]
    xadj_val_gpu = dataloader["xadj_val"].to(device)

    model = FReSCo(
        num_nodes=args.num_nodes,
        dyn_dim=args.dyn_dim,
        seq_x=args.seq_x,
        seq_y=args.seq_y,
        embedding_dim=args.embedding_dim,
        residual_channels=args.nhid,
        k=args.k,
        supports=supports,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    gradient_updated_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}", flush=True)
    print(f"Requires-grad parameters: {gradient_updated_params:,}", flush=True)
    print("Note: HFR parameters are counted, but the SGEF detach blocks prediction-loss gradients to HFR.", flush=True)

    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    warmup_epochs = 10
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs),
            CosineAnnealingLR(optimizer, T_max=args.epochs - warmup_epochs, eta_min=1e-5),
        ],
        milestones=[warmup_epochs],
    )

    best_val_loss = float("inf")
    wait = 0
    print("Starting training loop...", flush=True)
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        model.train()
        train_losses = []
        for iteration, (trainx, trainy, x_adj) in enumerate(
            generate_gpu_batches(x_train_gpu, y_train_gpu, xadj_train_gpu, args.batch_size, shuffle=True)
        ):
            optimizer.zero_grad()
            preds = model(trainx, x_adj).squeeze(-1)
            preds_unscaled = scaler.inverse_transform(preds).transpose(1, 2)

            loss_mae = masked_mae(preds_unscaled, trainy, null_val=0.0)
            loss_mape = masked_mape(preds_unscaled, trainy, null_val=0.0)
            loss = loss_mae + args.alpha * loss_mape
            if torch.isnan(loss):
                print(f"FATAL: Loss is NaN at epoch {epoch}, iteration {iteration}.", flush=True)
                sys.exit(1)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=5.0)
            optimizer.step()
            train_losses.append(loss.item())

            if iteration % args.print_every == 0:
                print(f"   Iter: {iteration:03d} | Mixed: {loss.item():.4f} | MAE: {loss_mae.item():.4f}", flush=True)

        model.eval()
        valid_losses = []
        with torch.no_grad():
            for valx, valy, x_adj in generate_gpu_batches(
                x_val_gpu, y_val_gpu, xadj_val_gpu, args.batch_size, shuffle=False
            ):
                preds = model(valx, x_adj).squeeze(-1)
                preds_unscaled = scaler.inverse_transform(preds).transpose(1, 2)
                loss_mae = masked_mae(preds_unscaled, valy, null_val=0.0)
                loss_mape = masked_mape(preds_unscaled, valy, null_val=0.0)
                valid_losses.append((loss_mae + args.alpha * loss_mape).item())

        train_loss = float(np.mean(train_losses))
        valid_loss = float(np.mean(valid_losses))
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch: {epoch:03d} | Train Loss: {train_loss:.4f} | Valid Loss: {valid_loss:.4f} "
            f"| LR: {current_lr:.6f} | Time: {time.time() - start_time:.2f}s",
            flush=True,
        )

        scheduler.step()
        if valid_loss < best_val_loss:
            best_val_loss = valid_loss
            wait = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"   [Valid loss improved. Saved to {best_model_path}]", flush=True)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}.", flush=True)
                break

    print("Training finished successfully.", flush=True)
    print(f"Best Validation Loss: {best_val_loss:.4f}", flush=True)
    print(f"Checkpoint: {best_model_path}", flush=True)


if __name__ == "__main__":
    main()
