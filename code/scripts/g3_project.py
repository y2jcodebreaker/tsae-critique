"""Gate G3 -- turn two timed short runs into a defensible 40k-step projection.

Two points separate fixed startup (model load, activation-buffer fill) from the
marginal per-step cost. Projecting from a single short run conflates them and
inflates the estimate.

Usage:  python -I code/g3_project.py <wall_1100> <wall_1500> [$/hr] [pods]

  $/hr  price of the card actually rented (default 2.09, RunPod A100 PCIe 80GB)
  pods  how many you can run in parallel (default 2, the A100 PCIe cap)
"""

import sys

N1, N2 = 1100, 1500  # must exceed the hardcoded warmup_steps=1000
STEPS = 40_000
DESIGNS = {
    "full: T, M2, Tp, M1 x 5 seeds": 20,
    "drop M2: T, Tp, M1 x 5 seeds": 15,
    "drop M2: T, Tp, M1 x 3 seeds": 9,
    "primary only: T, M1 x 5 seeds": 10,
}
PRICE_DEFAULT = 2.09  # RunPod A100 PCIe 80GB, observed 14 Dec 2026
PODS_DEFAULT = 2  # that card showed "2 max"
DEADLINE_H = 60.0  # wall-clock hours left before the report is due


def main() -> int:
    t1, t2 = float(sys.argv[1]), float(sys.argv[2])
    price = float(sys.argv[3]) if len(sys.argv) > 3 else PRICE_DEFAULT
    pods = int(sys.argv[4]) if len(sys.argv) > 4 else PODS_DEFAULT
    per_step = (t2 - t1) / (N2 - N1)
    startup = t1 - N1 * per_step
    run_h = (startup + STEPS * per_step) / 3600

    print(f"measured:  {N1} steps {t1:.1f}s   {N2} steps {t2:.1f}s")
    if per_step <= 0:
        print(f"  per-step cost : {per_step:.4f} s/step -- NON-POSITIVE")
        print("  ABORT: the longer run was not slower than the shorter one, so these")
        print("  timings carry more noise than signal. Re-run the gate on an idle pod")
        print("  before projecting anything. No projection is printed.")
        return 1
    print(f"  per-step cost : {per_step:.4f} s/step   ({1/per_step:.1f} steps/s)")
    print(f"  fixed startup : {startup:.1f} s")
    print(f"  one 40k run   : {run_h:.2f} GPU-hours")
    if startup < 0:
        print(
            "  WARNING: negative startup -> timings are noisy; treat as a lower bound"
        )
    print()
    print(
        f"  at ${price:.2f}/hr on {pods} pod(s), {DEADLINE_H:.0f}h until the deadline:\n"
    )
    print("  design                            runs   GPU-h    cost    wall    fits?")
    for name, runs in DESIGNS.items():
        gh = runs * run_h
        wall = gh / pods
        fits = "yes" if wall <= DEADLINE_H else "NO - too slow"
        print(
            f"  {name:32s} {runs:4d}  {gh:6.1f}  ${gh*price:7.2f}  {wall:5.1f}h  {fits}"
        )
    print()
    print(f"  pre-registration assumed 1.50 GPU-h/run. Measured: {run_h:.2f}.")
    ratio = run_h / 1.5
    verdict = (
        "UNDER budget - the original design stands"
        if ratio <= 1.1
        else "OVER budget - fall back to 3 seeds across all arms, as pre-registered"
    )
    print(f"  ratio {ratio:.2f}x -> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
