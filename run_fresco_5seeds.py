import os
import subprocess
import sys
import time


SEED_SPLITS = {
    0: [42, 123, 2026],
    1: [0, 999],
}

MODEL_ARGS = [
    "--seq_x",
    "14",
    "--seq_y",
    "7",
    "--num_nodes",
    "82",
    "--dyn_dim",
    "11",
    "--embedding_dim",
    "32",
    "--nhid",
    "32",
    "--k",
    "32",
]

TRAIN_ARGS = [
    "--data",
    "./data/TH",
    "--expid",
    os.environ.get("FRESCO_EXPID", "FReSCo_Main"),
    "--batch_size",
    "128",
    "--epochs",
    "300",
    "--patience",
    "30",
    "--alpha",
    "10000",
    "--print_every",
    "999999",
]

TEST_ARGS = [
    "--data_dir",
    "./data/TH",
    "--batch_size",
    "1024",
    "--latency_runs",
    "500",
    "--alpha",
    "10000",
]


def run_command(command, env, log_path):
    with open(log_path, "w") as log_file:
        log_file.write("$ " + " ".join(command) + "\n\n")
        log_file.flush()
        process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, env=env)
        return_code = process.wait()
        log_file.write(f"\n[returncode] {return_code}\n")
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def run_worker(gpu_id, seeds):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    log_dir = os.environ.get("FRESCO_LOG_DIR", "logs")
    checkpoint_dir = os.environ.get("FRESCO_CHECKPOINT_DIR", "models/checkpoints")
    result_dir = os.environ.get("FRESCO_RESULT_DIR", "results")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    for seed in seeds:
        expid = os.environ.get("FRESCO_EXPID", "FReSCo_Main")
        train_log = os.path.join(log_dir, f"fresco_gpu{gpu_id}_seed{seed}_train.log")
        test_log = os.path.join(log_dir, f"fresco_gpu{gpu_id}_seed{seed}_test.log")
        checkpoint = os.path.join(checkpoint_dir, f"{expid}_seed{seed}.pth")
        result = os.path.join(result_dir, f"fresco_eval_seed{seed}.json")

        train_cmd = [
            sys.executable,
            "train.py",
            "--device",
            "cuda:0",
            "--save_dir",
            checkpoint_dir,
            "--seed",
            str(seed),
            *MODEL_ARGS,
            *TRAIN_ARGS,
        ]
        test_cmd = [
            sys.executable,
            "test.py",
            "--device",
            "cuda:0",
            "--model_path",
            checkpoint,
            "--out_file",
            result,
            *MODEL_ARGS,
            *TEST_ARGS,
        ]

        if os.path.exists(checkpoint):
            print(f"[GPU {gpu_id}] checkpoint exists, skipping training seed {seed}", flush=True)
        else:
            print(f"[GPU {gpu_id}] training seed {seed}", flush=True)
            run_command(train_cmd, env, train_log)

        if os.path.exists(result):
            print(f"[GPU {gpu_id}] result exists, skipping testing seed {seed}", flush=True)
        else:
            print(f"[GPU {gpu_id}] testing seed {seed}", flush=True)
            run_command(test_cmd, env, test_log)


def main():
    start = time.time()
    workers = []
    for gpu_id, seeds in SEED_SPLITS.items():
        process = subprocess.Popen([sys.executable, __file__, "worker", str(gpu_id), ",".join(map(str, seeds))])
        workers.append((gpu_id, process))

    failed = []
    for gpu_id, process in workers:
        return_code = process.wait()
        if return_code != 0:
            failed.append((gpu_id, return_code))

    if failed:
        raise RuntimeError(f"Worker failures: {failed}")

    result_dir = os.environ.get("FRESCO_RESULT_DIR", "results")
    subprocess.check_call([sys.executable, "scripts/aggregate_results.py", result_dir])
    print(f"All seeds finished in {(time.time() - start) / 60:.2f} minutes.", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        run_worker(int(sys.argv[2]), [int(seed) for seed in sys.argv[3].split(",") if seed])
    else:
        main()
