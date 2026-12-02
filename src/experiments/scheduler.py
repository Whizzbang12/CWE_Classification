"""Choose experiment runs from the frozen grid and resolve the conditional confirmation tier.

This module keeps only the scientific rules of the original run scheduler:
- A run needs its dependencies (for example the teacher of an SSL run).
- The tier 'confirmation_improved' means the one confirm_* tier named in configs/experiments/confirmation_selection.json
  (see select_confirmation_variant.py). The confirm_* tiers cannot be named directly, so only the chosen method is run.

GPU detection, time and cost planning, disk checks and process management are not part of this repository.
To run a selected experiment, call src/training/run.py once per run, in dependency order:

  python src/experiments/scheduler.py --tiers core                    # list the runs of a tier and their dependencies
  python src/experiments/scheduler.py --tiers confirmation_improved   # needs configs/experiments/confirmation_selection.json
  python src/training/run.py --grid configs/experiments/experiment_grid.json --run-id <run id> --output <folder for runs>
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from training import paths

# Only ONE of the three confirm_* tiers is ever run: the one named in confirmation_selection.json.
CANDIDATE_TIERS = ["confirm_sslclass", "confirm_ssllong", "confirm_sslpool"]


def resolve_tiers(tiers, only, grid, selection_path):
    """Replace 'confirmation_improved' by the chosen tier, and refuse any other way to run a confirmation option."""
    guarded = {r["run_id"] for r in grid["runs"] if r.get("tier") in CANDIDATE_TIERS}
    direct = [t for t in tiers if t in CANDIDATE_TIERS]
    if direct:
        raise SystemExit(f"{direct}: name 'confirmation_improved' instead. Only the chosen method is run.")
    if "confirmation_improved" not in tiers and not guarded & set(only):
        return tiers
    selection = paths.read_json(selection_path)
    if not selection:
        raise SystemExit("No method is chosen yet. Run select_confirmation_variant.py after the 45 candidate runs are finished.")
    tier = f"confirm_{selection['variant']}"
    wrong = [i for i in only if i in guarded and next(r for r in grid["runs"] if r["run_id"] == i)["tier"] != tier]
    if wrong:
        raise SystemExit(f"{wrong}: not the chosen method ({selection['variant']})")
    return [tier if t == "confirmation_improved" else t for t in tiers]


def load_jobs(grid_path, tiers, only):
    """Selected runs and everything they depend on. Returns the grid, the jobs by run id and the ids that were added as dependencies."""
    grid = paths.read_json(grid_path)
    if grid is None:
        raise SystemExit(f"No grid file: {grid_path}")
    every = {r["run_id"]: r for r in grid["runs"]}
    if not tiers and not only:
        raise SystemExit("Choose what to list with --tiers or --only. The grid is a proposal, so nothing is selected by default.")
    chosen = [i for i, r in every.items() if r.get("tier") in tiers or i in only]
    unknown = set(only) - set(every)
    if unknown:
        raise SystemExit(f"Unknown run ids: {sorted(unknown)}")
    queue, selected = list(chosen), set()
    while queue:
        identifier = queue.pop()
        if identifier not in selected:
            selected.add(identifier)
            queue += every[identifier].get("depends_on", [])
    added = sorted(selected - set(chosen))
    jobs = {i: {"id": i, "tier": r.get("tier", ""), "priority": r.get("priority", 100), "depends_on": r.get("depends_on", []), "run": r} for i, r in every.items() if i in selected}
    return grid, jobs, added


def dependency_order(jobs):
    """Run ids in an order where every run comes after its dependencies (ties by priority, then by position in the grid)."""
    order, done = [], set()
    pending = list(jobs)
    while pending:
        ready = [i for i in pending if all(d in done or d not in jobs for d in jobs[i]["depends_on"])]
        if not ready:
            raise SystemExit(f"Circular dependency among {pending[:3]}")
        ready.sort(key=lambda i: (jobs[i]["priority"], pending.index(i)))
        nxt = ready[0]
        order.append(nxt)
        done.add(nxt)
        pending.remove(nxt)
    return order


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", default=str(paths.CONFIGS / "experiment_grid.json"))
    parser.add_argument("--tiers", default="", help="comma list of tiers; 'confirmation_improved' means the chosen confirmation method")
    parser.add_argument("--only", default="", help="comma list of run ids")
    parser.add_argument("--selection", default=str(paths.CONFIGS / "confirmation_selection.json"))
    args = parser.parse_args(argv)
    tiers = [t for t in args.tiers.split(",") if t]
    only = [x for x in args.only.split(",") if x]
    full_grid = paths.read_json(args.grid)
    if full_grid is None:
        raise SystemExit(f"No grid file: {args.grid}")
    tiers = resolve_tiers(tiers, only, full_grid, args.selection)
    _, jobs, added = load_jobs(args.grid, tiers, only)
    order = dependency_order(jobs)
    for identifier in order:
        print(identifier)
    print(f"runs: {len(order)} (dependencies added: {len(added)}); tiers: {sorted(set(tiers))}", file=sys.stderr)


if __name__ == "__main__":
    main()
