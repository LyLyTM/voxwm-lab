"""Benchmark tables for voxwm-lab.  Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F

from voxwm.core import (
    aliasing_pairs, cache_census, delta_breakeven_edits, drift_after_steps,
    dynamic_lag_iou, edit_conflict_census, edit_retention_census, flicker_prob,
    gate_census, gate_rates, independent_match_prob, lru_retention,
    plugin_iou, expected_retention_random_excursion, revisit_breakeven,
    revisit_mismatch, seam_match_prob, sparse_breakeven_density,
    stateful_drift, storage_bits,
)


def pct(x):
    return f"{float(x) * 100:.2f}%"


def main():
    print("== 1. Excursion: edit retention on return ==")
    print("distinct intervening chunks -> LRU cap 4 / cap 16 / explicit / regen")
    for d in (0, 1, 3, 4, 8, 15, 16, 64):
        print(d, pct(lru_retention(4, d)), pct(lru_retention(16, d)),
              pct(F(1)), pct(F(0)))
    print("random excursion, pool 32, cap 4: length -> retention")
    for length in (2, 4, 6, 8, 12, 20):
        print(length, pct(expected_retention_random_excursion(4, 32, length)))
    print("random excursion, pool 32, cap 16:")
    for length in (8, 12, 16, 24, 40):
        print(length, pct(expected_retention_random_excursion(16, 32, length)))
    print("census 3 other chunks, cap 2, excursion length -> retention")
    for length, r in edit_retention_census().items():
        print(length, pct(r))

    print("\n== 2. Cache census: 4 chunks, length 8, capacity 2 ==")
    c = cache_census()
    print("sequences", c["count"])
    for p, r in c["hit_rate"].items():
        print(p, pct(r))
    print("LRU below Belady share", pct(c["lru_below_belady_share"]),
          "mean gap", pct(c["mean_belady_gap"]))
    for cap in (1, 2, 3):
        cc = cache_census(4, 8, cap)
        print("cap", cap, "lru", pct(cc["hit_rate"]["lru"]),
              "belady", pct(cc["hit_rate"]["belady"]),
              "lfu", pct(cc["hit_rate"]["lfu"]))

    print("\n== 3. Static-preservation gate: threshold -> false-evolve / "
          "true-evolve / IoU ==")
    for t in (0, 1, 2, 3, 4):
        fe, te = gate_rates(t)
        print(t, pct(fe), pct(te), pct(plugin_iou(t)))
    print("IoU with dynamic share 50/50:")
    for t in (0, 1, 2, 3, 4):
        print(t, pct(plugin_iou(t, 50, 50)))
    print("gate census", gate_census())

    print("\n== 4. Drift compounding + revisit-mismatch confound ==")
    for q in (F(1, 100), F(1, 20), F(1, 5)):
        print("q", float(q), [pct(drift_after_steps(q, t))
                               for t in (1, 5, 10, 50, 200)])
    fe, te = gate_rates(2)
    for steps in (1, 5, 10, 50):
        print("steps", steps, "dynamic exact-move IoU",
              pct(dynamic_lag_iou(te, steps)))
    print("revisit mismatch vs frozen snapshot (80 static/20 dynamic, "
          "gate t=2, 10 steps):")
    print(" explicit map, correct dynamics:",
          pct(revisit_mismatch(80, 20, 0, fe, 10, True)))
    print(" explicit map, frozen dynamics :",
          pct(revisit_mismatch(80, 20, 0, fe, 10, False)))
    print(" cache lost 10 edits, correct  :",
          pct(revisit_mismatch(80, 20, 10, fe, 10, True)))

    print("\n== 5. Seam consistency on expansion ==")
    probs = [F(1, 2), F(3, 10), F(1, 5)]
    m = independent_match_prob(probs)
    print("independent per-cell match", pct(m))
    for border in (4, 8, 16, 32):
        print("border", border, "independent", pct(seam_match_prob(border, m)),
              "neighbour-conditioned r=0.95",
              pct(seam_match_prob(border, F(19, 20))),
              "r=0.99", pct(seam_match_prob(border, F(99, 100))))

    print("\n== 6. Storage: dense map vs edit delta vs cache ==")
    s = storage_bits(n_chunks=1000, cells_per_chunk=4096, bits_per_cell=4,
                     n_edits=5000, bits_per_edit=32, cache_capacity=16)
    print(s)
    print("delta breakeven edits (1000 chunks):",
          float(delta_breakeven_edits(1000, 4096, 4, 32)))
    print("sparse breakeven density (4 bit cell, 20 bit occupied):",
          pct(sparse_breakeven_density(4, 20)))
    for cost, penalty in ((1, 10), (1, 100), (5, 100)):
        print("revisit breakeven cost", cost, "penalty", penalty,
              pct(revisit_breakeven(cost, penalty)))

    print("\n== 7. Bounded-coordinate aliasing ==")
    for positions, window in ((16, 8), (32, 8), (64, 16), (256, 16),
                              (256, 64)):
        print("positions", positions, "window", window,
              "aliased pair share", pct(aliasing_pairs(positions, window)))

    print("\n== 8. Renderer flicker vs drift; edit conflicts ==")
    for e in (F(1, 100), F(1, 20), F(1, 10)):
        print("e", float(e), "stateless flicker", pct(flicker_prob(e)),
              "stateful wrong after 10/50 frames",
              pct(stateful_drift(e, 10)), pct(stateful_drift(e, 50)))
    print("edit conflict census (final = user edit):",
          {k: pct(v) for k, v in edit_conflict_census().items()})


if __name__ == "__main__":
    main()
