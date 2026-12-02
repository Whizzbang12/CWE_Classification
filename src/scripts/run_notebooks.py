"""Run notebooks from start to end with the repository root as working directory.

Usage (from the repository root):
  python src/scripts/run_notebooks.py --list
  python src/scripts/run_notebooks.py --prepare-paths
  python src/scripts/run_notebooks.py [--allow-training] [--in-place] diverse-vul big-vul mega-vul analysis diagnosis

A name means the notebook file src/notebooks/<group>/<name>.ipynb; a path that ends in .ipynb also works.
The notebooks are NOT changed. Several of them find their files from the current working directory ("ROOT = Path.cwd()"),
so they must run with the repository root as working directory. This script does that. The result is saved as a copy in
<local>/notebook_runs/executed/<name>.ipynb. Use --in-place only if you want to overwrite the notebook in the repository.

Notebooks that train or run models (analysis, diagnosis, diverse-vul, training_pipeline_validation) refuse to start
without --allow-training. They need a GPU, the raw datasets (see README.md) and hours of time.

--prepare-paths: the notebook dataset_integrity_and_leakage.ipynb reads src/analysis.ipynb. This option copies
src/notebooks/original/analysis.ipynb to src/analysis.ipynb (the copy is ignored by git) and lists private helper files that some cells need.

Printed text is copied to <name>.log while a cell runs. Cell times go to cell_times.csv, and GPU readings go to gpu_samples.csv
(only if nvidia-smi exists). Logs go to <local>/logs/notebook_runs/ (outside version control). Set NOTEBOOK_LOG_DIR to use another folder,
NOTEBOOK_KERNEL to use another Jupyter kernel (default: python3), and PROJECT_LOCAL_DIR to move <local> (default: <repository>/local).
The run stops at the first error.
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL = Path(os.environ.get("PROJECT_LOCAL_DIR", ROOT / "local"))
LOG_DIR = Path(os.environ.get("NOTEBOOK_LOG_DIR", LOCAL / "logs" / "notebook_runs"))
EXECUTED_DIR = LOCAL / "notebook_runs" / "executed"
KERNEL = os.environ.get("NOTEBOOK_KERNEL", "python3")
TRAINING = {"analysis", "diagnosis", "diverse-vul", "training_pipeline_validation"}
PRIVATE_HELPERS = ["src/plot_rq2_control.py", "src/task01_rebuild.py", "results/task01/reused_models.csv", "results/project_split.csv"]
current = {"notebook": "", "cell": ""}


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def notebooks():
    return sorted((ROOT / "src" / "notebooks").rglob("*.ipynb"))


def find(name):
    if name.endswith(".ipynb"):
        path = Path(name)
        return path if path.is_absolute() else ROOT / path
    hits = [p for p in notebooks() if p.stem == name]
    if len(hits) != 1:
        raise SystemExit(f"{name}: {len(hits)} notebooks with this name in src/notebooks/")
    return hits[0]


def append(path, row):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def sample_gpu():
    query = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu", "--format=csv,noheader,nounits"]
    while True:
        try:
            util, memory, power, temperature = subprocess.check_output(query, text=True).strip().split(", ")
            append(LOG_DIR / "gpu_samples.csv", {"time": stamp(), **current, "util_percent": util, "memory_mib": memory, "power_w": power, "temp_c": temperature})
        except Exception as error:  # a missed reading must not stop the run
            print("GPU reading failed:", error, flush=True)
        time.sleep(30)


def prepare_paths():
    legacy = ROOT / "src" / "analysis.ipynb"
    source = ROOT / "src" / "notebooks" / "original" / "analysis.ipynb"
    if legacy.exists():
        print(f"exists: {legacy.relative_to(ROOT)}")
    elif source.exists():
        shutil.copy2(source, legacy)
        print(f"copied {source.relative_to(ROOT)} to {legacy.relative_to(ROOT)} (ignored by git)")
    for helper in PRIVATE_HELPERS:
        print(f"{'found  ' if (ROOT / helper).exists() else 'MISSING'} {helper}  (private file that some notebook cells need; see README.md)")


def run(path, in_place):
    from nbclient import NotebookClient
    import nbformat

    name = path.stem
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None
    target = path if in_place else EXECUTED_DIR / f"{name}.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)

    class LoggingClient(NotebookClient):
        stream_log = None

        def process_message(self, msg, cell, cell_index):
            if self.stream_log and msg["msg_type"] == "stream":
                self.stream_log.write(msg["content"]["text"])
                self.stream_log.flush()
            return super().process_message(msg, cell, cell_index)

    client = LoggingClient(nb, timeout=None, kernel_name=KERNEL, resources={"metadata": {"path": str(ROOT)}}, record_timing=True)
    kernelspec = nb.metadata.get("kernelspec")
    code_cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    start_all = time.time()
    with open(LOG_DIR / f"{name}.log", "a", encoding="utf-8") as log:
        client.stream_log = log
        with client.setup_kernel():
            for number, index in enumerate(code_cells, 1):
                current.update(notebook=name, cell=str(index))
                log.write(f"\n===== {stamp()} | cell {index} ({number}/{len(code_cells)})\n")
                log.flush()
                print(stamp(), name, f"cell {index} ({number}/{len(code_cells)})", flush=True)
                start, status = time.time(), "ok"
                try:
                    client.execute_cell(nb.cells[index], index)
                except Exception as error:
                    status = "error"
                    log.write(f"\nERROR: {error}\n")
                    raise
                finally:
                    append(LOG_DIR / "cell_times.csv", {"finished": stamp(), "notebook": name, "cell": index, "seconds": round(time.time() - start, 1), "status": status})
                    if kernelspec:
                        nb.metadata["kernelspec"] = kernelspec
                    nbformat.write(nb, target)
    print(stamp(), name, f"finished in {(time.time() - start_all) / 60:.1f} min; saved to {target}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--list", action="store_true", help="list the notebooks and stop")
    parser.add_argument("--prepare-paths", action="store_true", help="make the legacy file src/analysis.ipynb and report missing private files, then stop")
    parser.add_argument("--allow-training", action="store_true", help="allow notebooks that train or run models")
    parser.add_argument("--in-place", action="store_true", help="overwrite the notebook in the repository (default: save a copy outside it)")
    args = parser.parse_args(argv)
    if args.list:
        for p in notebooks():
            print(f"{p.relative_to(ROOT).as_posix():80s} {'trains or runs models' if p.stem in TRAINING else ''}")
        return
    if args.prepare_paths:
        prepare_paths()
        return
    if not args.names:
        parser.error("name at least one notebook (nothing runs by default)")
    selected = [find(n) for n in args.names]
    blocked = [p.stem for p in selected if p.stem in TRAINING and not args.allow_training]
    if blocked:
        raise SystemExit(f"{blocked} train or run models. Add --allow-training if you really want that (GPU and hours needed).")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    # Ask Windows not to go to sleep while this process runs. The setting ends with the process.
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    if shutil.which("nvidia-smi"):
        threading.Thread(target=sample_gpu, daemon=True).start()
    for path in selected:
        run(path, args.in_place)
    print(stamp(), "ALL DONE", flush=True)


if __name__ == "__main__":
    main()
