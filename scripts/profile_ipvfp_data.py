import argparse
import csv
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SPLITS = ["train", "val", "test"]


def as_float(x):
    if isinstance(x, (np.integer, np.floating)):
        return float(x)
    return x


def basic_stats(values, percentiles=True):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {}
    out = {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0,
        "min": float(np.min(finite)),
        "median": float(np.median(finite)),
        "max": float(np.max(finite)),
        "zero_ratio": float(np.mean(finite == 0)),
    }
    if percentiles:
        for p in [1, 5, 10, 25, 75, 90, 95, 99]:
            out[f"p{p}"] = float(np.percentile(finite, p))
    return out


def sampled_percentiles(chunks, max_samples=2_000_000):
    samples = []
    total = 0
    rng = np.random.default_rng(20260603)
    for arr in chunks:
        flat = np.asarray(arr).reshape(-1)
        n = flat.size
        if n == 0:
            continue
        take = min(max(1, max_samples // max(1, len(chunks))), n)
        if n <= take:
            samples.append(flat.astype(np.float64, copy=False))
        else:
            idx = rng.choice(n, size=take, replace=False)
            samples.append(flat[idx].astype(np.float64, copy=False))
        total += n
    if not samples:
        return {}
    sample = np.concatenate(samples)
    out = {"sample_size": int(sample.size), "population_size": int(total)}
    for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
        out[f"p{p}_sampled"] = float(np.percentile(sample, p))
    return out


def load_npz(data_dir, split):
    return np.load(Path(data_dir) / f"{split}.npz")


def collect_shape_stats(data_dir):
    out = {}
    for split in SPLITS:
        z = load_npz(data_dir, split)
        out[split] = {}
        for key in z.files:
            arr = z[key]
            out[split][key] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "min": float(np.nanmin(arr)),
                "max": float(np.nanmax(arr)),
                "mean": float(np.nanmean(arr)),
                "std": float(np.nanstd(arr)),
            }
        z.close()
    total_windows = sum(out[s]["x"]["shape"][0] for s in SPLITS)
    seq_x = out["train"]["x"]["shape"][1]
    seq_y = out["train"]["y"]["shape"][1]
    out["summary"] = {
        "total_windows": int(total_windows),
        "seq_x": int(seq_x),
        "seq_y": int(seq_y),
        "num_nodes": int(out["train"]["x"]["shape"][2]),
        "input_channels": int(out["train"]["x"]["shape"][3]),
        "dynamic_edge_channels": int(out["train"]["x_adj"]["shape"][4]),
        "inferred_original_time_steps_if_sliding_windows": int(total_windows + seq_x + seq_y - 1),
    }
    return out


def collect_flow_arrays(data_dir):
    x_flow, y_flow, x_weekday, y_weekday = [], [], [], []
    for split in SPLITS:
        z = load_npz(data_dir, split)
        x_flow.append(z["x"][..., 0].astype(np.float64))
        y_flow.append(z["y"][..., 0].astype(np.float64))
        x_weekday.append(z["x"][..., 1].astype(np.float64))
        y_weekday.append(z["y"][..., 1].astype(np.float64))
        z.close()
    return x_flow, y_flow, x_weekday, y_weekday


def collect_flow_stats(data_dir):
    x_flow, y_flow, x_weekday, y_weekday = collect_flow_arrays(data_dir)
    all_x = np.concatenate([a.reshape(-1) for a in x_flow])
    all_y = np.concatenate([a.reshape(-1) for a in y_flow])
    all_flow = np.concatenate([all_x, all_y])
    all_x_w = np.concatenate([a.reshape(-1) for a in x_weekday])
    all_y_w = np.concatenate([a.reshape(-1) for a in y_weekday])

    y_by_node = np.concatenate([a.reshape(-1, a.shape[2]) for a in y_flow], axis=0)
    node_rows = []
    for node in range(y_by_node.shape[1]):
        vals = y_by_node[:, node]
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1))
        node_rows.append(
            {
                "node": int(node),
                "mean": mean,
                "std": std,
                "cv": float(std / mean) if abs(mean) > 1e-9 else None,
                "median": float(np.median(vals)),
                "p90": float(np.percentile(vals, 90)),
                "p95": float(np.percentile(vals, 95)),
                "p99": float(np.percentile(vals, 99)),
                "max": float(np.max(vals)),
                "zero_ratio": float(np.mean(vals == 0)),
            }
        )

    weekday_rows = []
    y_w = np.concatenate([a.reshape(-1) for a in y_weekday])
    y_v = np.concatenate([a.reshape(-1) for a in y_flow])
    for wd in sorted(np.unique(y_w)):
        mask = y_w == wd
        weekday_rows.append(
            {
                "weekday": int(wd),
                "count": int(mask.sum()),
                "mean_flow": float(np.mean(y_v[mask])),
                "median_flow": float(np.median(y_v[mask])),
                "p95_flow": float(np.percentile(y_v[mask], 95)),
                "zero_ratio": float(np.mean(y_v[mask] == 0)),
            }
        )

    return {
        "x_flow": basic_stats(all_x),
        "y_flow": basic_stats(all_y),
        "all_flow": basic_stats(all_flow),
        "x_weekday_values": sorted([int(v) for v in np.unique(all_x_w)]),
        "y_weekday_values": sorted([int(v) for v in np.unique(all_y_w)]),
        "node_stats": node_rows,
        "weekday_stats": weekday_rows,
    }


def collect_static_graph_stats(data_dir):
    path = Path(data_dir) / "static_adj.npy"
    if not path.exists():
        path = Path(data_dir) / "dtw_weighted_TH_adj.npy"
    adj = np.load(path).astype(np.float64)
    n = adj.shape[0]
    offdiag = ~np.eye(n, dtype=bool)
    positive = adj > 0
    positive_offdiag = positive & offdiag
    weights = adj[positive_offdiag]
    out_degree = positive_offdiag.sum(axis=1)
    in_degree = positive_offdiag.sum(axis=0)
    weighted_out = (adj * offdiag).sum(axis=1)
    weighted_in = (adj * offdiag).sum(axis=0)
    asym = np.abs(adj - adj.T)
    rows = []
    for node in range(n):
        rows.append(
            {
                "node": int(node),
                "out_degree": int(out_degree[node]),
                "in_degree": int(in_degree[node]),
                "weighted_out_degree": float(weighted_out[node]),
                "weighted_in_degree": float(weighted_in[node]),
            }
        )
    return {
        "path": str(path),
        "shape": list(adj.shape),
        "num_nodes": int(n),
        "nonzero_all": int(positive.sum()),
        "nonzero_offdiag": int(positive_offdiag.sum()),
        "density_offdiag": float(positive_offdiag.sum() / (n * (n - 1))),
        "diagonal_nonzero": int(np.diag(adj).astype(bool).sum()),
        "weight_stats_offdiag_nonzero": basic_stats(weights) if weights.size else {},
        "out_degree_stats": basic_stats(out_degree, percentiles=True),
        "in_degree_stats": basic_stats(in_degree, percentiles=True),
        "weighted_out_degree_stats": basic_stats(weighted_out, percentiles=True),
        "asymmetry_mean_abs": float(np.mean(asym)),
        "asymmetry_max_abs": float(np.max(asym)),
        "node_graph_stats": rows,
    }


def collect_dynamic_edge_stats(data_dir):
    feature_acc = [
        {
            "count": 0,
            "nonzero": 0,
            "sum": 0.0,
            "sumsq": 0.0,
            "min": math.inf,
            "max": -math.inf,
            "chunks": [],
            "nonzero_chunks": [],
            "vol_sum": 0.0,
            "vol_count": 0,
        }
        for _ in range(11)
    ]
    activity_acc = [
        {
            "x_adj_count": 0,
            "x_adj_nonzero": 0,
            "y_adj_count": 0,
            "y_adj_nonzero": 0,
        }
        for _ in range(11)
    ]
    sample_rows = []
    split_rows = []

    for split in SPLITS:
        z = load_npz(data_dir, split)
        x_adj = z["x_adj"].astype(np.float32)
        y_adj = z["y_adj"]
        n_samples = x_adj.shape[0]
        density = np.mean(x_adj > 0, axis=(1, 2, 3, 4))
        volatility = np.mean(np.abs(np.diff(x_adj, axis=1)), axis=(1, 2, 3, 4))
        split_rows.append(
            {
                "split": split,
                "samples": int(n_samples),
                "density_mean": float(np.mean(density)),
                "density_std": float(np.std(density, ddof=1)) if n_samples > 1 else 0.0,
                "volatility_mean": float(np.mean(volatility)),
                "volatility_std": float(np.std(volatility, ddof=1)) if n_samples > 1 else 0.0,
                "volatility_min": float(np.min(volatility)),
                "volatility_max": float(np.max(volatility)),
            }
        )
        for i in range(n_samples):
            sample_rows.append(
                {
                    "split": split,
                    "sample_index": int(i),
                    "dynamic_density": float(density[i]),
                    "dynamic_volatility": float(volatility[i]),
                }
            )

        diff = np.abs(np.diff(x_adj, axis=1))
        for k in range(x_adj.shape[-1]):
            vals = x_adj[..., k]
            y_vals = y_adj[..., k]
            activity_acc[k]["x_adj_count"] += vals.size
            activity_acc[k]["x_adj_nonzero"] += int(np.count_nonzero(vals))
            activity_acc[k]["y_adj_count"] += y_vals.size
            activity_acc[k]["y_adj_nonzero"] += int(np.count_nonzero(y_vals))
            acc = feature_acc[k]
            acc["count"] += vals.size
            acc["nonzero"] += int(np.count_nonzero(vals))
            acc["sum"] += float(np.sum(vals, dtype=np.float64))
            acc["sumsq"] += float(np.sum(vals.astype(np.float64) ** 2))
            acc["min"] = min(acc["min"], float(np.min(vals)))
            acc["max"] = max(acc["max"], float(np.max(vals)))
            acc["chunks"].append(vals.reshape(-1))
            nz = vals[vals > 0]
            if nz.size:
                acc["nonzero_chunks"].append(nz.reshape(-1))
            dvals = diff[..., k]
            acc["vol_sum"] += float(np.sum(dvals, dtype=np.float64))
            acc["vol_count"] += dvals.size
        z.close()

    feature_rows = []
    for k, acc in enumerate(feature_acc):
        count = acc["count"]
        mean = acc["sum"] / count if count else 0.0
        var = max(acc["sumsq"] / count - mean**2, 0.0) if count else 0.0
        sampled = sampled_percentiles(acc["chunks"])
        sampled_nz = sampled_percentiles(acc["nonzero_chunks"]) if acc["nonzero_chunks"] else {}
        feature_rows.append(
            {
                "feature": f"E{k + 1}",
                "feature_index": int(k),
                "count": int(count),
                "nonzero_count": int(acc["nonzero"]),
                "nonzero_ratio": float(acc["nonzero"] / count) if count else 0.0,
                "mean": float(mean),
                "std": float(math.sqrt(var)),
                "min": float(acc["min"]),
                "max": float(acc["max"]),
                "volatility_mean_abs_diff": float(acc["vol_sum"] / acc["vol_count"]) if acc["vol_count"] else 0.0,
                **sampled,
                **{f"nonzero_{k2}": v for k2, v in sampled_nz.items()},
            }
        )

    activity_rows = []
    for k, acc in enumerate(activity_acc):
        x_count = acc["x_adj_count"]
        y_count = acc["y_adj_count"]
        activity_rows.append(
            {
                "feature": f"E{k + 1}",
                "feature_index": int(k),
                "x_adj_nonzero_count": int(acc["x_adj_nonzero"]),
                "x_adj_nonzero_ratio": float(acc["x_adj_nonzero"] / x_count) if x_count else 0.0,
                "y_adj_nonzero_count": int(acc["y_adj_nonzero"]),
                "y_adj_nonzero_ratio": float(acc["y_adj_nonzero"] / y_count) if y_count else 0.0,
                "active_in_x_adj": bool(acc["x_adj_nonzero"] > 0),
                "active_in_y_adj": bool(acc["y_adj_nonzero"] > 0),
            }
        )

    return {
        "feature_stats": feature_rows,
        "channel_activity": activity_rows,
        "split_dynamic_stats": split_rows,
        "sample_dynamic_stats": sample_rows,
        "sample_dynamic_summary": {
            "density": basic_stats([r["dynamic_density"] for r in sample_rows]),
            "volatility": basic_stats([r["dynamic_volatility"] for r in sample_rows]),
        },
    }


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def flatten_stats_for_csv(stats):
    rows = []

    def add(table, row, metric, value):
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        rows.append({"table": table, "row": row, "metric": metric, "value": value})

    for split, data in stats["shapes"].items():
        if split == "summary":
            for k, v in data.items():
                add("shape_summary", "all", k, v)
        else:
            for arr_name, arr_stats in data.items():
                for k, v in arr_stats.items():
                    add("shape", f"{split}.{arr_name}", k, v)

    for name in ["x_flow", "y_flow", "all_flow"]:
        for k, v in stats["flow"][name].items():
            add("flow", name, k, v)

    for k, v in stats["static_graph"].items():
        if k != "node_graph_stats":
            add("static_graph", "summary", k, v)

    for row in stats["dynamic_edges"]["feature_stats"]:
        for k, v in row.items():
            add("dynamic_feature", row["feature"], k, v)

    return rows


def plot_outputs(stats, out_dir):
    fig_dir = Path(out_dir) / "ipvfp_data_profile_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Flow distribution, log1p.
    x_flow, y_flow, _, _ = collect_flow_arrays(stats["_data_dir"])
    all_y = np.concatenate([a.reshape(-1) for a in y_flow])
    plt.figure(figsize=(7, 4))
    plt.hist(np.log1p(all_y), bins=80, color="#2f6f9f", alpha=0.85)
    plt.xlabel("log1p(target flow)")
    plt.ylabel("count")
    plt.title("IPVFP target flow distribution")
    plt.tight_layout()
    plt.savefig(fig_dir / "flow_distribution_log1p.png", dpi=200)
    plt.close()

    # Node mean rank.
    node_stats = stats["flow"]["node_stats"]
    node_mean = np.array([r["mean"] for r in node_stats])
    plt.figure(figsize=(7, 4))
    plt.plot(np.sort(node_mean)[::-1], marker="o", markersize=2, linewidth=1.2, color="#7b4ab1")
    plt.xlabel("node rank by mean target flow")
    plt.ylabel("mean target flow")
    plt.title("Node-level flow long-tail profile")
    plt.tight_layout()
    plt.savefig(fig_dir / "node_mean_flow_rank.png", dpi=200)
    plt.close()

    # Weekday mean.
    weekday_rows = stats["flow"]["weekday_stats"]
    plt.figure(figsize=(7, 4))
    plt.bar([r["weekday"] for r in weekday_rows], [r["mean_flow"] for r in weekday_rows], color="#3b8b6d")
    plt.xlabel("weekday code")
    plt.ylabel("mean target flow")
    plt.title("Target flow by weekday code")
    plt.tight_layout()
    plt.savefig(fig_dir / "weekday_mean_flow.png", dpi=200)
    plt.close()

    # Static out-degree distribution.
    graph_rows = stats["static_graph"]["node_graph_stats"]
    plt.figure(figsize=(7, 4))
    plt.hist([r["out_degree"] for r in graph_rows], bins=30, color="#b35c37", alpha=0.85)
    plt.xlabel("static graph out-degree")
    plt.ylabel("nodes")
    plt.title("Static graph degree distribution")
    plt.tight_layout()
    plt.savefig(fig_dir / "static_out_degree_distribution.png", dpi=200)
    plt.close()

    # Dynamic feature nonzero ratio.
    dyn_rows = stats["dynamic_edges"]["feature_stats"]
    plt.figure(figsize=(8, 4))
    plt.bar([r["feature"] for r in dyn_rows], [r["nonzero_ratio"] for r in dyn_rows], color="#4c78a8")
    plt.xlabel("anonymous dynamic edge feature")
    plt.ylabel("nonzero ratio")
    plt.title("Dynamic edge feature sparsity")
    plt.tight_layout()
    plt.savefig(fig_dir / "dynamic_feature_nonzero_ratio.png", dpi=200)
    plt.close()

    # Dynamic volatility distribution.
    vol = np.array([r["dynamic_volatility"] for r in stats["dynamic_edges"]["sample_dynamic_stats"]])
    plt.figure(figsize=(7, 4))
    plt.hist(vol, bins=60, color="#d28e2d", alpha=0.85)
    plt.xlabel("sample dynamic volatility")
    plt.ylabel("windows")
    plt.title("Dynamic edge volatility across windows")
    plt.tight_layout()
    plt.savefig(fig_dir / "dynamic_volatility_distribution.png", dpi=200)
    plt.close()

    return sorted(str(p) for p in fig_dir.glob("*.png"))


def fmt_num(x, digits=4):
    if x is None:
        return "NA"
    if isinstance(x, str):
        return x
    if abs(float(x)) >= 1000:
        return f"{float(x):,.2f}"
    return f"{float(x):.{digits}g}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def write_markdown(stats, out_dir):
    shape = stats["shapes"]["summary"]
    flow = stats["flow"]
    static = stats["static_graph"]
    dyn = stats["dynamic_edges"]
    figs = stats["figures"]

    top_nodes = sorted(flow["node_stats"], key=lambda r: r["mean"], reverse=True)[:10]
    top_cv = sorted([r for r in flow["node_stats"] if r["cv"] is not None], key=lambda r: r["cv"], reverse=True)[:10]
    dyn_features = dyn["feature_stats"]
    active_x = [r["feature"] for r in dyn["channel_activity"] if r["active_in_x_adj"]]
    active_y = [r["feature"] for r in dyn["channel_activity"] if r["active_in_y_adj"]]

    lines = []
    lines.append("# IPVFP Processed Data Profile")
    lines.append("")
    lines.append("This profile is computed from the processed benchmark tensors available in `data/TH`. It is not an audit of the original logistics transaction records. Original station names, raw dates, order-level cleaning rules, and the business names of the dynamic edge channels are not available in the processed files; therefore, dynamic edge channels are reported as anonymous dimensions `E1`--`E11`.")
    lines.append("")
    lines.append("## Basic Tensor Structure")
    lines.append("")
    lines.append(md_table(
        ["Split", "x", "y", "x_adj", "y_adj"],
        [
            [
                split,
                stats["shapes"][split]["x"]["shape"],
                stats["shapes"][split]["y"]["shape"],
                stats["shapes"][split]["x_adj"]["shape"],
                stats["shapes"][split]["y_adj"]["shape"],
            ]
            for split in SPLITS
        ],
    ))
    lines.append("")
    lines.append(md_table(
        ["Item", "Value"],
        [
            ["Total windows", shape["total_windows"]],
            ["Inferred original time steps if generated by sliding windows", shape["inferred_original_time_steps_if_sliding_windows"]],
            ["History length", shape["seq_x"]],
            ["Prediction length", shape["seq_y"]],
            ["Nodes", shape["num_nodes"]],
            ["Input channels", shape["input_channels"]],
            ["Dynamic edge channels", shape["dynamic_edge_channels"]],
        ],
    ))
    lines.append("")
    lines.append("The two node feature channels visible in the processed tensors are: channel 0 = target flow/package volume; channel 1 = weekday code with values 1--7.")
    lines.append("")
    lines.append("## Flow Distribution")
    lines.append("")
    rows = []
    for name, label in [("x_flow", "Historical x flow"), ("y_flow", "Future target y flow"), ("all_flow", "All visible flow values")]:
        s = flow[name]
        rows.append([label, fmt_num(s["mean"]), fmt_num(s["std"]), fmt_num(s["median"]), fmt_num(s["p90"]), fmt_num(s["p95"]), fmt_num(s["p99"]), fmt_num(s["max"]), fmt_num(s["zero_ratio"])])
    lines.append(md_table(["Scope", "Mean", "Std", "Median", "P90", "P95", "P99", "Max", "Zero ratio"], rows))
    lines.append("")
    lines.append("The target distribution is highly skewed: most node-time values are small, while a small number of high-volume observations reach the million scale. This supports treating MAE and IDMAPE as operationally meaningful aggregate error metrics rather than relying only on pointwise percentage errors.")
    lines.append("")
    lines.append("## Node-Level Heterogeneity")
    lines.append("")
    lines.append("Top nodes by mean target flow:")
    lines.append("")
    lines.append(md_table(["Node", "Mean", "Std", "CV", "P95", "P99", "Max"], [[r["node"], fmt_num(r["mean"]), fmt_num(r["std"]), fmt_num(r["cv"]), fmt_num(r["p95"]), fmt_num(r["p99"]), fmt_num(r["max"])] for r in top_nodes]))
    lines.append("")
    lines.append("Top nodes by coefficient of variation:")
    lines.append("")
    lines.append(md_table(["Node", "Mean", "Std", "CV", "P95", "P99", "Max"], [[r["node"], fmt_num(r["mean"]), fmt_num(r["std"]), fmt_num(r["cv"]), fmt_num(r["p95"]), fmt_num(r["p99"]), fmt_num(r["max"])] for r in top_cv]))
    lines.append("")
    lines.append("## Weekday Code Profile")
    lines.append("")
    lines.append(md_table(["Weekday", "Count", "Mean flow", "Median flow", "P95 flow", "Zero ratio"], [[r["weekday"], r["count"], fmt_num(r["mean_flow"]), fmt_num(r["median_flow"]), fmt_num(r["p95_flow"]), fmt_num(r["zero_ratio"])] for r in flow["weekday_stats"]]))
    lines.append("")
    lines.append("## Static Graph Profile")
    lines.append("")
    lines.append(md_table(
        ["Metric", "Value"],
        [
            ["Path", static["path"]],
            ["Shape", static["shape"]],
            ["Off-diagonal nonzero edges", static["nonzero_offdiag"]],
            ["Off-diagonal density", fmt_num(static["density_offdiag"])],
            ["Diagonal nonzero", static["diagonal_nonzero"]],
            ["Mean absolute asymmetry", fmt_num(static["asymmetry_mean_abs"])],
            ["Max absolute asymmetry", fmt_num(static["asymmetry_max_abs"])],
            ["Out-degree mean", fmt_num(static["out_degree_stats"]["mean"])],
            ["Out-degree p95", fmt_num(static["out_degree_stats"]["p95"])],
            ["Out-degree max", fmt_num(static["out_degree_stats"]["max"])],
        ],
    ))
    lines.append("")
    lines.append("## Dynamic Edge Profile")
    lines.append("")
    lines.append("The processed tensors allocate 11 anonymous dynamic edge channels. In the available `x_adj` and `y_adj` tensors, only `E1` and `E2` contain nonzero values; `E3`--`E11` are all-zero reserved channels. The table below summarizes the historical dynamic edge tensor `x_adj`.")
    lines.append("")
    lines.append(f"Active channels in `x_adj`: {', '.join(active_x) if active_x else 'none'}. Active channels in `y_adj`: {', '.join(active_y) if active_y else 'none'}.")
    lines.append("")
    lines.append(md_table(
        ["Feature", "Nonzero ratio", "Mean", "Std", "P95 sampled", "P99 sampled", "Mean abs temporal diff"],
        [
            [
                r["feature"],
                fmt_num(r["nonzero_ratio"]),
                fmt_num(r["mean"]),
                fmt_num(r["std"]),
                fmt_num(r.get("p95_sampled")),
                fmt_num(r.get("p99_sampled")),
                fmt_num(r["volatility_mean_abs_diff"]),
            ]
            for r in dyn_features
        ],
    ))
    lines.append("")
    lines.append("Dynamic graph density and volatility by split:")
    lines.append("")
    lines.append(md_table(
        ["Split", "Samples", "Density mean", "Density std", "Volatility mean", "Volatility std", "Volatility min", "Volatility max"],
        [
            [
                r["split"],
                r["samples"],
                fmt_num(r["density_mean"]),
                fmt_num(r["density_std"]),
                fmt_num(r["volatility_mean"]),
                fmt_num(r["volatility_std"]),
                fmt_num(r["volatility_min"]),
                fmt_num(r["volatility_max"]),
            ]
            for r in dyn["split_dynamic_stats"]
        ],
    ))
    lines.append("")
    lines.append("## Generated Figures")
    lines.append("")
    for fig in figs:
        lines.append(f"- `{fig}`")
    lines.append("")
    lines.append("## Manuscript Wording Recommendation")
    lines.append("")
    lines.append("Use the following constrained wording:")
    lines.append("")
    lines.append("> We use a processed IPVFP benchmark tensor derived from prior work. Since original logistics transaction records, raw station identifiers, raw date ranges, and business names of dynamic edge channels are not available in the released processed data, this paper profiles the benchmark at the tensor level. The processed data contain 82 anonymized operational nodes, 592 sliding windows, 14-step historical inputs, 7-step prediction targets, two node features (flow and weekday code), and 11 anonymized dynamic edge channels, of which two contain nonzero values in the processed tensors. The flow distribution is strongly long-tailed, and the observed dynamic edge tensor is sparse and time-varying, which motivates treating IPVFP as a noisy dynamic operational-network forecasting benchmark rather than a standard road-traffic diffusion dataset.")
    lines.append("")
    lines.append("Avoid claiming raw business details that are not recoverable from the processed benchmark, such as exact calendar date ranges, station names, promotion labels, or semantic names of the dynamic edge channels. Also avoid describing all 11 channels as effective business attributes, because `E3`--`E11` are all-zero in the released processed tensors.")

    out_path = Path(out_dir) / "ipvfp_data_profile.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="../data/TH")
    parser.add_argument("--out_dir", default=".")
    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "_data_dir": str(data_dir),
        "profile_type": "processed_benchmark_tensor_profile",
        "limitations": [
            "Original raw logistics records are not available.",
            "Raw calendar date range is not available in processed tensors.",
            "Node names and business identities are anonymized/unavailable.",
            "The dynamic edge feature names are unavailable; channels are reported as E1--E11.",
            "Only E1 and E2 contain nonzero values in the processed x_adj/y_adj tensors; E3--E11 are all-zero reserved channels.",
        ],
        "shapes": collect_shape_stats(data_dir),
        "flow": collect_flow_stats(data_dir),
        "static_graph": collect_static_graph_stats(data_dir),
        "dynamic_edges": collect_dynamic_edge_stats(data_dir),
    }
    stats["figures"] = plot_outputs(stats, out_dir)

    json_path = out_dir / "ipvfp_data_profile_stats.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2, default=as_float)

    write_csv(out_dir / "ipvfp_data_profile_tables.csv", flatten_stats_for_csv(stats))
    write_csv(out_dir / "ipvfp_node_stats.csv", stats["flow"]["node_stats"])
    write_csv(out_dir / "ipvfp_weekday_stats.csv", stats["flow"]["weekday_stats"])
    write_csv(out_dir / "ipvfp_static_node_graph_stats.csv", stats["static_graph"]["node_graph_stats"])
    write_csv(out_dir / "ipvfp_dynamic_feature_stats.csv", stats["dynamic_edges"]["feature_stats"])
    write_csv(out_dir / "ipvfp_dynamic_channel_activity.csv", stats["dynamic_edges"]["channel_activity"])
    write_csv(out_dir / "ipvfp_dynamic_sample_stats.csv", stats["dynamic_edges"]["sample_dynamic_stats"])
    md_path = write_markdown(stats, out_dir)

    print(json.dumps({
        "markdown": md_path,
        "json": str(json_path),
        "out_dir": str(out_dir),
        "figures": stats["figures"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
