# test.py
import argparse
import json
import os
import time

import numpy as np
import torch

import utils.data_loader as data_loader
from models.fresco import FReSCo
from utils.metrics import calculate_all_metrics


def configure_torch():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def measure_latency_and_throughput(model, sample_x, sample_adj, device, num_runs=500):
    model.eval()
    bs1_x = sample_x[0:1].clone().to(device)
    bs1_adj = sample_adj[0:1].clone().to(device)

    bs_large = min(1024, sample_x.size(0))
    bs_large_x = sample_x[:bs_large].clone().to(device)
    bs_large_adj = sample_adj[:bs_large].clone().to(device)

    for _ in range(50):
        with torch.no_grad():
            _ = model(bs1_x, bs1_adj)

    latencies = []
    for _ in range(num_runs):
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        with torch.no_grad():
            _ = model(bs1_x, bs1_adj)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start_time) * 1000)

    for _ in range(50):
        with torch.no_grad():
            _ = model(bs_large_x, bs_large_adj)

    throughput_times = []
    for _ in range(num_runs):
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        with torch.no_grad():
            _ = model(bs_large_x, bs_large_adj)
        torch.cuda.synchronize()
        throughput_times.append(((time.perf_counter() - start_time) * 1000) / bs_large)

    return float(np.mean(latencies)), float(np.std(latencies)), float(np.mean(throughput_times)), float(np.std(throughput_times))


def measure_flops_and_params(model, sample_x, sample_adj):
    total_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    requires_grad_params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    try:
        from thop import profile

        macs, _ = profile(model, inputs=(sample_x[0:1], sample_adj[0:1]), verbose=False)
        flops_g = (macs * 2) / 1e9
    except ImportError:
        flops_g = "N/A (thop not installed)"
    except Exception as exc:
        flops_g = f"N/A ({exc})"

    return total_params_m, requires_grad_params_m, flops_g


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data/TH")
    parser.add_argument("--out_file", type=str, default="./results/fresco_eval.json")

    parser.add_argument("--seq_x", type=int, default=14)
    parser.add_argument("--seq_y", type=int, default=7)
    parser.add_argument("--num_nodes", type=int, default=82)
    parser.add_argument("--dyn_dim", type=int, default=11)
    parser.add_argument("--nhid", type=int, default=32)
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=10000.0)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--latency_runs", type=int, default=500)

    args = parser.parse_args()
    configure_torch()
    device = torch.device(args.device)

    print("Loading test data...", flush=True)
    dataloader = data_loader.load_dataset(args.data_dir, args.batch_size, args.batch_size, args.batch_size, device)
    scaler = dataloader["scaler"]

    x_test = dataloader["x_test"].to(device).transpose(1, 3)
    y_test = dataloader["y_test"].to(device).transpose(1, 3)[:, 0, :, :]
    xadj_test = dataloader["xadj_test"].to(device)

    static_adj_path = os.path.join(args.data_dir, "static_adj.npy")
    if not os.path.exists(static_adj_path):
        static_adj_path = os.path.join(args.data_dir, "dtw_weighted_TH_adj.npy")
    supports = [torch.tensor(np.load(static_adj_path), dtype=torch.float32, device=device)]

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

    print(f"Loading checkpoint from: {args.model_path}", flush=True)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    print("Profiling hardware metrics...", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    params_m, requires_grad_params_m, flops_g = measure_flops_and_params(model, x_test, xadj_test)
    lat_mean, lat_std, thru_mean, thru_std = measure_latency_and_throughput(
        model, x_test, xadj_test, device, num_runs=args.latency_runs
    )
    peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    print("Evaluating prediction accuracy on test set...", flush=True)
    outputs = []
    with torch.no_grad():
        for i in range(0, x_test.size(0), args.batch_size):
            preds = model(x_test[i : i + args.batch_size], xadj_test[i : i + args.batch_size]).squeeze(-1)
            outputs.append(preds)

    yhat = torch.cat(outputs, dim=0)[: y_test.size(0), ...]
    preds_unscaled = scaler.inverse_transform(yhat).transpose(1, 2)
    global_metrics = calculate_all_metrics(preds_unscaled, y_test)

    per_horizon_metrics = {}
    for t in range(args.seq_y):
        step_pred = preds_unscaled[:, :, t]
        step_real = y_test[:, :, t]
        per_horizon_metrics[f"Horizon_{t + 1}"] = calculate_all_metrics(step_pred, step_real)
        print(f"Horizon {t + 1} - MAE: {per_horizon_metrics[f'Horizon_{t + 1}']['MAE']:.4f}", flush=True)

    report = {
        "FReSCo": {
            "Config": {
                "embedding_dim": args.embedding_dim,
                "k": args.k,
                "nhid": args.nhid,
                "seq_x": args.seq_x,
                "seq_y": args.seq_y,
                "alpha": args.alpha,
            },
            "Hardware": {
                "Params_M": params_m,
                "Requires_Grad_Params_M": requires_grad_params_m,
                "FLOPs_GFLOPs": flops_g,
                "True_Latency_ms_request_BS1": {"mean": lat_mean, "std": lat_std},
                "Throughput_ms_sample_BS1024": {"mean": thru_mean, "std": thru_std},
                "Peak_Memory_MB": peak_memory_mb,
            },
            "Global": {k: {"mean": v, "std": 0.0} for k, v in global_metrics.items()},
            "Per_Horizon": {
                h_key: {m_key: {"mean": m_val, "std": 0.0} for m_key, m_val in h_val.items()}
                for h_key, h_val in per_horizon_metrics.items()
            },
        }
    }

    os.makedirs(os.path.dirname(args.out_file), exist_ok=True)
    with open(args.out_file, "w") as f:
        json.dump(report, f, indent=4)

    print(f"Evaluation complete. JSON report saved to: {args.out_file}", flush=True)
    print(f"Params: {params_m:.4f}M | Latency: {lat_mean:.4f}ms | Peak Mem: {peak_memory_mb:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
