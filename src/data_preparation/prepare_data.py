"""Download the public data and models and tokenize everything once, before the workers start.

  python src/data_preparation/prepare_data.py --tiers core [--grid configs/experiments/experiment_grid.json]

Tokenizing once avoids that every run, on every GPU, does the same work.
"""

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "experiments"))

import pandas as pd

import scheduler
from training import encoders, paths, pool as pools, protocols, runs, sources, storage


def needed_tables(grid, tiers, only=()):
    """For each (encoder, length, preprocessing): the functions that the selected runs read."""
    wanted = {}
    selected = {r["run_id"] for r in grid["runs"] if r["tier"] in tiers or r["run_id"] in only}
    by_id = {r["run_id"]: r for r in grid["runs"]}
    queue = list(selected)
    while queue:
        for dependency in by_id[queue.pop()].get("depends_on", []):
            if dependency not in selected:
                selected.add(dependency)
                queue.append(dependency)
    loaded, pool_tables = {}, {}
    for identifier in sorted(selected):
        config = runs.full_config({**grid.get("defaults", {}), **by_id[identifier]["config"], "run_id": identifier})
        if config["method"] == "llm":
            continue
        name = config["protocol"]
        if name not in loaded:
            loaded[name] = protocols.Protocol(name)
        p = loaded[name]
        key = (paths.fingerprint(config.get("encoder_spec") or config["encoder"]), config["max_length"], config["preprocessing"])
        entry = wanted.setdefault(key, {"config": config, "tables": {}})
        entry["tables"].setdefault((name, "all"), p.functions[["row_id", "code_id", "source"]])
        ratio = config["predict_nonvulnerable_ratio"]
        if ratio:
            if name not in pool_tables:
                pool_tables[name] = pools.load_pool(name)[0]
            _, unlabeled = p.split(config["label_fraction"], config["seed"])
            count = pools.mixture_count(len(unlabeled), ratio, len(pool_tables[name]))
            key_pool = (name, "pool", config["seed"], count)
            if key_pool not in entry["tables"]:
                entry["tables"][key_pool] = pools.sample(pool_tables[name], config["seed"], count)
    return wanted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", default=str(paths.CONFIGS / "experiment_grid.json"))
    parser.add_argument("--tiers", default="core")
    parser.add_argument("--only", default="", help="comma list of run ids: prepare only what these runs and their teachers need")
    parser.add_argument("--download-models-only", action="store_true")
    args = parser.parse_args(argv)
    grid = paths.read_json(args.grid)
    only = [x for x in args.only.split(",") if x]
    tiers = set() if only else set(args.tiers.split(","))
    if "confirmation_improved" in tiers:
        tiers = set(scheduler.resolve_tiers(sorted(tiers), [], grid, paths.CONFIGS / "confirmation_selection.json"))
    wanted = needed_tables(grid, tiers, set(only))
    # Public data, model files and the token cache need little space; check before downloading.
    storage.require(paths.cache_dir(), 2.0, 1.0, "downloads and the token cache")
    started = time.time()
    summary = []
    for entry in wanted.values():
        config = entry["config"]
        spec = encoders.encoder_spec(config.get("encoder_spec") or config["encoder"])
        print(f"{spec['name']}: model files", flush=True)
        encoders.load_model(spec, 2)
        if args.download_models_only:
            continue
        cache = encoders.TokenCache(spec, config["max_length"], config["preprocessing"])
        table = pd.concat(entry["tables"].values()).drop_duplicates("code_id")
        missing = cache.missing(table.code_id)
        print(f"{spec['name']} ({config['preprocessing']}): {len(table)} functions, {len(missing)} to tokenize", flush=True)
        part = table[table.code_id.isin(set(missing))]
        # Several small files keep the memory use low.
        for start in range(0, len(part), 20000):
            cache.add(sources.codes_for(part.iloc[start:start + 20000]))
            print(f"  {min(start + 20000, len(part))} of {len(part)}", flush=True)
        summary.append({"encoder": spec["name"], "preprocessing": config["preprocessing"], "functions": len(table), "newly_tokenized": len(missing), "cache_key": cache.key})
    size = sum(p.stat().st_size for p in paths.cache_dir().rglob("*") if p.is_file()) if paths.cache_dir().exists() else 0
    paths.write_json(paths.cache_dir() / "prepare_data.json", {"tiers": sorted(tiers), "only": only, "caches": summary, "seconds": round(time.time() - started, 1), "cache_bytes": size})
    print(f"done in {time.time() - started:.0f} s; cache size {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
