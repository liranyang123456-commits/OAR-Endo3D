"""Run each fixed C3VD study sequence with identical reconstruction settings."""

import argparse
from pathlib import Path
import subprocess
import sys

from compare_runs import FACTORIAL
from fetch_c3vd_study import EXTENSION, SEQUENCES


def run_sequence(args, sequence, path):
    out = args.output / sequence
    out.mkdir(parents=True, exist_ok=True)
    shared = ["--sequence", str(path), "--calibration", str(args.calibration)]
    if args.raft_checkpoint:
        shared += ["--raft-checkpoint", str(args.raft_checkpoint)]

    def stage(name, arm, extra=()):
        log_path = out / f"{arm}-{name}.log"
        command = [sys.executable, "-u", "prototype.py", name, *shared, "--out", str(out / arm), *extra]
        with log_path.open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print(f"{sequence} {arm} {name} failed; see {log_path}", flush=True)
        return not result.returncode

    raw = out / "vggt"
    stereo = [
        "--stereo-root", ".local/vendor/gs2mesh",
        "--stereo-checkpoint", ".local/checkpoints/DLNR_Middlebury.pth",
    ]
    complete = True
    for arm in args.arms or FACTORIAL:
        folder = out / arm
        initializer = ["--initializer", arm]
        if arm == "vggt":
            initializer += ["--vggt-checkpoint", str(args.vggt_checkpoint)]
        elif arm == "endo3r":
            initializer += ["--endo3r-root", str(args.endo3r_root), "--endo3r-checkpoint", str(args.endo3r_checkpoint)]
        else:
            initializer += ["--seed-run", str(raw)]
        if not (folder / "split.json").is_file() and not stage("fit", arm, initializer):
            complete = False
            if arm == "vggt":
                break
            continue
        if arm == "vggt-ba" or args.virtual_all:
            if not (folder / "metrics.json").is_file():
                flags = stereo + (["--real-mvs"] if arm == "vggt-ba" else [])
                if not (stage("refine", arm, flags) and stage("evaluate", arm)):
                    complete = False
                    continue
        elif not (folder / "metrics_baseline.json").is_file() and not stage("baseline", arm):
            complete = False
            continue
        print(f"{sequence} {arm} finished", flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sequence", action="append", choices=tuple(SEQUENCES | EXTENSION))
    parser.add_argument("--arm", dest="arms", action="append", choices=(*FACTORIAL, "endo3r"))
    parser.add_argument("--cecum-t1-a", type=Path, help="Optional path to the original C3VD archive extraction")
    parser.add_argument("--vggt-checkpoint", type=Path)
    parser.add_argument("--endo3r-root", type=Path)
    parser.add_argument("--endo3r-checkpoint", type=Path)
    parser.add_argument("--raft-checkpoint", type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--virtual-all", action="store_true")
    args = parser.parse_args()
    arms = args.arms or FACTORIAL
    if "vggt" in arms and not args.vggt_checkpoint:
        parser.error("--vggt-checkpoint is required when fitting the VGGT arm")
    if "endo3r" in arms and not (args.endo3r_root and args.endo3r_checkpoint):
        parser.error("Endo3R requires its upstream repository and checkpoint")
    statuses = []
    for sequence in args.sequence or SEQUENCES:
        path = args.cecum_t1_a if sequence == "cecum_t1_a" and args.cecum_t1_a else args.data_root / sequence
        statuses.append(run_sequence(args, sequence, path))
    return 0 if all(statuses) else 1


if __name__ == "__main__":
    sys.exit(main())
