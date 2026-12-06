"""Section 6 and 8.2 of the technical report: memory and time of the train-row stages on a large
table, from the model's sizes and unit A's measured constants (`large-table-research.md` §2).

- The interleaved stages need the cell state of every train row after each block pair
  (rows x columns x E float32), because block i + 1's column summaries read it. The row ICL needs
  two vectors of one head per layer and train row (bf16).
- Three exact ways to get the summaries of B block pairs when the state does not fit on the GPU:
  keep it on the host (today: 2 (B - 1) copies of the state), recompute (for block i, run the
  train rows again through pairs 1 .. i - 1 in chunks and keep nothing: (B + 1) / 2 passes'
  worth of GPU work instead of 1), or keep the state after some pairs only.
- An approximation: summaries from a subset of the train rows, every row streamed once.

Arithmetic only; the measured constants are quoted from the profile (job <job_id>).

    uv run --no-project --with numpy python -I training/scripts/report_checks/c03_state_cost.py
"""

from __future__ import annotations

E, B, N_INDUCING = 256, 6, 256  # cell width, block pairs, inducing points
ICL_LAYERS, HEAD_DIM = 24, 64
GB = 1e9
# measured, one member, one H100 (maps_router: 200,000 train rows x 771 columns)
GPU_SECONDS_PER_CELL = 58.2 / (200_000 * 771)  # cell encoder + summaries + block pairs
COPY_SECONDS_PER_GB = {
    "GPU_1xH100": 1.0,
    "GPU_8xH100": 2.8,
}  # all 2 (B - 1) copies of 1 GB of state
ICL_SECONDS_PER_PAIR = 2.4e-10


def state_gb(rows: int, columns: int) -> float:
    return rows * columns * E * 4 / GB


def icl_kv_gb(rows: int) -> float:
    return ICL_LAYERS * 2 * rows * HEAD_DIM * 2 / GB  # keys and values, one head, bf16


def summaries_gb(columns: int) -> float:
    return B * columns * N_INDUCING * E * 4 / GB


def main() -> None:
    print("memory of one member's train context (GB)")
    print("   rows        columns   cell state   ICL keys/values   column summaries")
    for rows, columns in (
        (50_000, 771),
        (200_000, 771),
        (1_000_000, 771),
        (1_000_000, 100),
        (1_000_000, 17),
    ):
        print(
            f"   {rows:>9,}   {columns:>5}   {state_gb(rows, columns):>9.1f}   "
            f"{icl_kv_gb(rows):>10.2f}   {summaries_gb(columns):>10.2f}"
        )
    assert abs(state_gb(200_000, 771) - 157.9) < 0.1  # the profile's 157.9 GB
    assert abs(icl_kv_gb(1_000_000) - 6.14) < 0.01

    print("train-row stages of one member, seconds (GPU work + host copies)")
    print("   rows        columns   node         offload   recompute   subset summaries (50K)")
    for rows, columns in ((200_000, 771), (1_000_000, 771), (1_000_000, 100)):
        gpu = GPU_SECONDS_PER_CELL * rows * columns
        for node, rate in COPY_SECONDS_PER_GB.items():
            offload = gpu + rate * state_gb(rows, columns)
            recompute = gpu * (B + 1) / 2
            subset = gpu + GPU_SECONDS_PER_CELL * 50_000 * columns * (B - 1) / 2
            print(
                f"   {rows:>9,}   {columns:>5}   {node:<11}  {offload:>7.0f}   {recompute:>7.0f}   "
                f"{subset:>7.0f}"
            )
    gpu = GPU_SECONDS_PER_CELL * 200_000 * 771
    assert abs(gpu + 1.0 * state_gb(200_000, 771) - 216.1) < 0.5  # measured wall time: 219.6 s
    # recompute beats the host state when 2.5 passes of GPU work cost less than the copies
    for node, rate in COPY_SECONDS_PER_GB.items():
        seconds_per_gb_gpu = GPU_SECONDS_PER_CELL / (E * 4 / GB)
        print(
            f"   {node}: recompute {(B - 1) / 2 * seconds_per_gb_gpu:.2f} s per GB of state"
            " against "
            f"{rate:.1f} s per GB of copies"
        )
    print("row ICL of one member, seconds (rows x (rows + test rows) pairs)")
    for rows, test in ((50_000, 250_000), (200_000, 250_000), (1_000_000, 250_000)):
        print(
            f"   {rows:>9,} rows, {test:,} test rows:"
            f" {ICL_SECONDS_PER_PAIR * rows * (rows + test):>6.0f}"
        )
    print("ok")


if __name__ == "__main__":
    main()
