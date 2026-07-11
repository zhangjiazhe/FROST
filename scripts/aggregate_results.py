import json
import os
import sys

import numpy as np


SEEDS = [42, 123, 2026, 0, 999]
MODEL_NAME = "FReSCo"


def calc_stats(values, decimals=6):
    return {
        "mean": round(float(np.mean(values)), decimals),
        "std": round(float(np.std(values, ddof=1)), decimals),
    }


def aggregate_metrics(results_dir="./results"):
    raw_data = {
        "Global": {"MAE": [], "RMSE": [], "MAPE": [], "IDMAPE": []},
        "Per_Horizon": {f"Horizon_{i}": {"MAE": [], "RMSE": [], "MAPE": [], "IDMAPE": []} for i in range(1, 8)},
        "Hardware": {
            "True_Latency_mean": [],
            "Throughput_mean": [],
            "Peak_Memory_MB": [],
            "Params_M": None,
            "Requires_Grad_Params_M": None,
            "FLOPs_GFLOPs": None,
        },
        "Config": None,
    }

    print(f"Reading {len(SEEDS)} seed result files from {results_dir}...")
    for seed in SEEDS:
        file_path = os.path.join(results_dir, f"fresco_eval_seed{seed}.json")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Missing seed result: {file_path}")

        with open(file_path, "r") as f:
            data = json.load(f)[MODEL_NAME]

        if raw_data["Config"] is None:
            raw_data["Config"] = data.get("Config", {})

        for metric in raw_data["Global"]:
            raw_data["Global"][metric].append(data["Global"][metric]["mean"])

        for horizon_key in raw_data["Per_Horizon"]:
            for metric in raw_data["Per_Horizon"][horizon_key]:
                raw_data["Per_Horizon"][horizon_key][metric].append(data["Per_Horizon"][horizon_key][metric]["mean"])

        raw_data["Hardware"]["True_Latency_mean"].append(data["Hardware"]["True_Latency_ms_request_BS1"]["mean"])
        raw_data["Hardware"]["Throughput_mean"].append(data["Hardware"]["Throughput_ms_sample_BS1024"]["mean"])
        raw_data["Hardware"]["Peak_Memory_MB"].append(data["Hardware"]["Peak_Memory_MB"])

        if raw_data["Hardware"]["Params_M"] is None:
            raw_data["Hardware"]["Params_M"] = data["Hardware"]["Params_M"]
        if raw_data["Hardware"]["Requires_Grad_Params_M"] is None:
            raw_data["Hardware"]["Requires_Grad_Params_M"] = data["Hardware"]["Requires_Grad_Params_M"]
        if raw_data["Hardware"]["FLOPs_GFLOPs"] is None:
            raw_data["Hardware"]["FLOPs_GFLOPs"] = data["Hardware"]["FLOPs_GFLOPs"]

    report = {MODEL_NAME: {"Config": raw_data["Config"], "Global": {}, "Per_Horizon": {}, "Hardware": {}}}

    for metric, values in raw_data["Global"].items():
        report[MODEL_NAME]["Global"][metric] = calc_stats(values)

    for horizon_key, horizon_metrics in raw_data["Per_Horizon"].items():
        report[MODEL_NAME]["Per_Horizon"][horizon_key] = {}
        for metric, values in horizon_metrics.items():
            report[MODEL_NAME]["Per_Horizon"][horizon_key][metric] = calc_stats(values)

    report[MODEL_NAME]["Hardware"] = {
        "Params_M": raw_data["Hardware"]["Params_M"],
        "Requires_Grad_Params_M": raw_data["Hardware"]["Requires_Grad_Params_M"],
        "FLOPs_GFLOPs": raw_data["Hardware"]["FLOPs_GFLOPs"],
        "Peak_Memory_MB": calc_stats(raw_data["Hardware"]["Peak_Memory_MB"], decimals=4),
        "True_Latency_ms_request_BS1": calc_stats(raw_data["Hardware"]["True_Latency_mean"], decimals=6),
        "Throughput_ms_sample_BS1024": calc_stats(raw_data["Hardware"]["Throughput_mean"], decimals=6),
    }

    os.makedirs(results_dir, exist_ok=True)
    out_file = os.path.join(results_dir, "fresco_aggregated_final.json")
    with open(out_file, "w") as f:
        json.dump(report, f, indent=4)

    global_metrics = report[MODEL_NAME]["Global"]
    hardware = report[MODEL_NAME]["Hardware"]
    print(f"Aggregated report saved to: {out_file}")
    print("Global metrics:")
    print(f"MAE:    {global_metrics['MAE']['mean']:.4f} +/- {global_metrics['MAE']['std']:.4f}")
    print(f"RMSE:   {global_metrics['RMSE']['mean']:.4f} +/- {global_metrics['RMSE']['std']:.4f}")
    print(f"MAPE:   {global_metrics['MAPE']['mean']:.6f} +/- {global_metrics['MAPE']['std']:.6f}")
    print(f"IDMAPE: {global_metrics['IDMAPE']['mean']:.6f} +/- {global_metrics['IDMAPE']['std']:.6f}")
    print("Hardware:")
    print(f"Params (M): {hardware['Params_M']:.6f}")
    print(f"Requires-grad params (M): {hardware['Requires_Grad_Params_M']:.6f}")
    print(f"FLOPs (G): {hardware['FLOPs_GFLOPs']}")


if __name__ == "__main__":
    result_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("FRESCO_RESULT_DIR", "./results")
    aggregate_metrics(result_dir)
