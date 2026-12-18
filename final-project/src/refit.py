"""Independently runnable CPU job for the model-refit sensitivity analysis."""
import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .data import load, ROOT
from .uncertainty import resample_fits


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--jobs", type=int, default=4)
    args.add_argument("--replicates", type=int, default=1000)
    args.add_argument("--file", type=Path, default=ROOT / ".build/refit.npy")
    opt = args.parse_args()
    opt.file.parent.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(1):
        samples = resample_fits(load(), opt.replicates, opt.jobs)
    assert samples.shape[0] == opt.replicates and np.isfinite(samples).all()
    np.save(opt.file, samples, allow_pickle=False)
    print(f"Completed {len(samples)} two-sample bootstrap replicates.")


if __name__ == "__main__":
    main()
