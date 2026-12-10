"""Standalone CPU entry point for the team notebook's FC1 cycle estimates."""

from argparse import ArgumentParser
from math import ceil

ceildiv = lambda a, b: (a + b - 1) // b

# ---------- 硬體假設 ----------
P = 16                    # 16×16 systolic array
K, N = 192, 768            # FC1: [tokens,192] × [192,768]
LAYERS = 12
PRUNE_BLOCK = 4            # 前4層不prune，後8層使用縮短序列
ORIGINAL_TOKENS = 197
PANEL_ROWS = 32

ACT_BYTES = 1              # FC1 A8
WEIGHT_BYTES = 1           # FC1 W8
OUTPUT_BYTES = 4           # INT32 accumulator output
LOADER_RATE = 64           # weight elements / cycle

# Selector 的假設吞吐量；之後用 RTL 數據取代
SCORE_LANES = 16           # FP32 square-accumulate elements / cycle
SCORE_INPUT_BYTES = 4      # 對應目前 Python 的 FP32 token score
COMPACT_BYTES_PER_CYCLE = 16
QUANT_ELEMENTS_PER_CYCLE = 16

# ---------- FC1 分析模型 ----------
def fc1_cost(tokens, bandwidth):
    """
    Serialized reference：
    每個 activation panel 載入一次；
    每個 panel 的全部 column tiles 重新載入 weights；
    load / compute / store 不重疊。
    """
    compute = 0
    memory = 0
    traffic = 0
    tile_count = 0

    for m0 in range(0, tokens, PANEL_ROWS):
        rows = min(PANEL_ROWS, tokens - m0)

        a_bytes = rows * K * ACT_BYTES
        memory += ceildiv(a_bytes, bandwidth)
        traffic += a_bytes

        for n0 in range(0, N, P):
            cols = min(P, N - n0)

            # INT8 weights + 每個 output channel 的 FP32 scale
            w_bytes = K * cols * WEIGHT_BYTES + 4 * cols
            memory += max(
                ceildiv(w_bytes, bandwidth),
                ceildiv(K * cols, LOADER_RATE)
            )
            traffic += w_bytes

            for m1 in range(0, rows, P):
                valid_rows = min(P, rows - m1)
                compute += K + 2 * P - 2
                tile_count += 1

                out_bytes = valid_rows * cols * OUTPUT_BYTES
                memory += ceildiv(out_bytes, bandwidth)
                traffic += out_bytes

    return {
        "compute": compute,
        "memory": memory,
        "serialized": compute + memory,
        # 樂觀下界：忽略啟動、尾端、buffer 相依造成的 overlap 損失
        "overlap_lower_bound": max(compute, memory),
        "traffic_bytes": traffic,
        "tiles": tile_count,
        "tile_fill_pct":
            100 * tokens * N / (tile_count * P * P)
    }

# ---------- Selector：只執行一次 ----------
def selector_cost(kept_tokens):
    patches = ORIGINAL_TOKENS - 1
    kept_patches = kept_tokens - 1

    # 1. 從 SRAM 讀取 FP32 token，計算 sum(x²)
    # 假設讀取與 arithmetic 可串流重疊
    score_cycles = max(
        ceildiv(patches * K, SCORE_LANES),
        ceildiv(
            patches * K * SCORE_INPUT_BYTES,
            COMPACT_BYTES_PER_CYCLE
        )
    )

    # 2. 簡單 sorted-list top-k：
    # 每個 candidate 最多比較 kept_patches 次，
    # 每 cycle 一次 compare/update（保守預算）
    topk_cycles = patches * kept_patches

    # 3. 按原 token 順序 compact，包含 CLS
    # 同一 SRAM port 上的 read + write
    compact_cycles = ceildiv(
        2 * kept_tokens * K * SCORE_INPUT_BYTES,
        COMPACT_BYTES_PER_CYCLE
    )

    # 4. 轉成 FC1 A8 的額外 conversion pass
    # 吞吐量假設包含必要 scale / rounding 處理
    quant_cycles = ceildiv(
        kept_tokens * K, QUANT_ELEMENTS_PER_CYCLE
    )

    return {
        "score": score_cycles,
        "topk": topk_cycles,
        "compact": compact_cycles,
        "quant": quant_cycles,
        "total": (
            score_cycles + topk_cycles
            + compact_cycles + quant_cycles
        )
    }

def simulate_fc1(tokens, bw, prefetch, store_overlap):
    P, K, N = 16, 192, 768
    panel_rows = 32
    mem_t = compute_t = compute_busy = 0

    for m0 in range(0, tokens, panel_rows):
        rows = min(panel_rows, tokens - m0)

        # Panel 邊界先排空；載入 A8 activation
        mem_t = max(mem_t, compute_t) + ceildiv(rows * K, bw)

        weight_free = [mem_t, mem_t]
        output_free = [mem_t, mem_t]
        weight_ready = {}
        output_id = 0

        def load_weight(col):
            nonlocal mem_t
            cols = min(P, N - col * P)
            payload = K * cols + 4 * cols   # W8 + scales

            mem_t = max(mem_t, weight_free[col % 2])
            mem_t += max(
                ceildiv(payload, bw),
                ceildiv(K * cols, 64)
            )
            weight_ready[col] = mem_t

        load_weight(0)

        for col in range(ceildiv(N, P)):
            if col not in weight_ready:
                load_weight(col)

            # 固定策略：下一組 weight prefetch 優先
            if prefetch and col + 1 < ceildiv(N, P):
                load_weight(col + 1)

            cols = min(P, N - col * P)

            for r0 in range(0, rows, P):
                valid_rows = min(P, rows - r0)
                slot = output_id % 2

                start = max(
                    compute_t,
                    weight_ready[col],
                    output_free[slot]
                )
                last_compute_end = start + K + 2 * P - 2
                compute_t = last_compute_end
                compute_busy += K + 2 * P - 2

                # Weight loads / output stores 共用外部 memory port
                mem_t = max(mem_t, last_compute_end)
                mem_t += ceildiv(valid_rows * cols * 4, bw)

                output_free[slot] = mem_t
                output_id += 1

                if not store_overlap:
                    compute_t = mem_t

            # Weight buffer 在最後一次使用後才可覆寫
            weight_free[col % 2] = last_compute_end

    return max(mem_t, compute_t), compute_busy


def workload_cycles(patch_keep_ratio, bandwidth, prefetch, store_overlap):
    """Estimate twelve FC1 layers and the one-time selector overhead."""
    if not 0 < patch_keep_ratio <= 1 or bandwidth < 1:
        raise ValueError("Expected a keep ratio in (0, 1] and positive bandwidth")
    patches = ORIGINAL_TOKENS - 1
    kept = 1 + ceil(patches * patch_keep_ratio)
    full, _ = simulate_fc1(ORIGINAL_TOKENS, bandwidth, prefetch, store_overlap)
    short, _ = simulate_fc1(kept, bandwidth, prefetch, store_overlap)
    overhead = selector_cost(kept)["total"] if kept < ORIGINAL_TOKENS else 0
    return PRUNE_BLOCK * full + (LAYERS - PRUNE_BLOCK) * short + overhead


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bandwidth", type=int, default=16, help="Bytes per cycle")
    parser.add_argument("--keep", type=float, default=0.75, help="Fraction of patch tokens to keep")
    parser.add_argument("--schedule", choices=("serialized", "prefetch", "store", "combined"),
                        default="combined")
    args = parser.parse_args()
    if not 0 < args.keep <= 1 or args.bandwidth < 1:
        parser.error("Require 0 < --keep <= 1 and --bandwidth >= 1")
    estimate = workload_cycles(args.keep, args.bandwidth,
                               args.schedule in ("prefetch", "combined"),
                               args.schedule in ("store", "combined"))
    print(f"{estimate:,} estimated cycles for 12 FC1 layers")


if __name__ == "__main__":
    main()
