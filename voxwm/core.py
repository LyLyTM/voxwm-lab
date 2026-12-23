"""Exact rational toy models for explicit voxel world models.

Inspired by the abstract of arXiv:2612.37697 (VoxWM).  This lab does NOT
reproduce the authors' system or benchmarks.  It defines its own small,
explicit models so that every number is a Fraction computed exactly:

* an explicit global voxel map (unbounded, exact addressing) versus a
  bounded rollout memory (chunk cache: LRU / FIFO / LFU / Belady) versus
  stateless regeneration from a prior;
* static-preservation gating for off-screen evolution (score threshold,
  false-evolve / missed-evolve, plug-in IoU, drift compounding);
* neighbour-conditioned spatial expansion (seam consistency);
* bounded-coordinate aliasing, renderer flicker vs drift, edit conflicts,
  and storage cost (dense map vs sparse edit delta vs cache).
"""
from fractions import Fraction
from itertools import product

F = Fraction


# ---------------------------------------------------------------- excursion
def lru_retention(capacity, distinct_intervening):
    """Home chunk edited, then `distinct_intervening` other distinct chunks
    visited, then return.  LRU cache of `capacity` chunks keeps home iff
    fewer than `capacity` distinct chunks intervened."""
    return F(1) if distinct_intervening < capacity else F(0)


def regen_retention(edit_matches_prior):
    """Stateless regeneration reproduces the prior, not the edit."""
    return F(1) if edit_matches_prior else F(0)


def expected_retention_random_excursion(capacity, pool, length):
    """Excursion of `length` steps, each step a uniform chunk from a pool of
    `pool` chunks != home.  Retention iff the number of DISTINCT intervening
    chunks < capacity.  Exact via Stirling numbers of the second kind."""
    # S(length, k) by recurrence
    stirling = [F(0)] * (length + 1)
    stirling[0] = F(1)
    for n in range(1, length + 1):
        new = [F(0)] * (length + 1)
        for k in range(1, n + 1):
            new[k] = stirling[k - 1] + k * stirling[k]
        stirling = new
    total = F(pool) ** length
    kept = F(0)
    for k in range(0, min(capacity, pool + 1)):
        if k > length:
            break
        # choose k distinct chunks from pool, surjections onto them
        from math import comb, factorial
        kept += comb(pool, k) * factorial(k) * stirling[k]
    return kept / total


# ------------------------------------------------------------------- caches
def simulate_cache(sequence, capacity, policy):
    """Return (hits, misses) for a chunk-visit sequence."""
    cache = []          # order depends on policy
    freq = {}
    hits = misses = 0
    for i, chunk in enumerate(sequence):
        freq[chunk] = freq.get(chunk, 0) + 1
        if chunk in cache:
            hits += 1
            if policy == "lru":
                cache.remove(chunk)
                cache.append(chunk)
            continue
        misses += 1
        if capacity == 0:
            continue
        if len(cache) >= capacity:
            if policy in ("lru", "fifo"):
                cache.pop(0)
            elif policy == "lfu":
                victim = min(cache, key=lambda c: (freq[c], cache.index(c)))
                cache.remove(victim)
            elif policy == "belady":
                def next_use(c):
                    for j in range(i + 1, len(sequence)):
                        if sequence[j] == c:
                            return j
                    return len(sequence) + 1
                cache.remove(max(cache, key=next_use))
            else:
                raise ValueError(policy)
        cache.append(chunk)
    return hits, misses


def cache_census(n_chunks=4, length=8, capacity=2):
    """All sequences; mean hit rate per policy + share where LRU < Belady."""
    policies = ("lru", "fifo", "lfu", "belady")
    totals = {p: F(0) for p in policies}
    lru_below = 0
    gap_sum = F(0)
    count = 0
    for seq in product(range(n_chunks), repeat=length):
        count += 1
        hits = {}
        for p in policies:
            h, _ = simulate_cache(seq, capacity, p)
            hits[p] = h
            totals[p] += F(h, length)
        if hits["lru"] < hits["belady"]:
            lru_below += 1
        gap_sum += F(hits["belady"] - hits["lru"], length)
    return {
        "count": count,
        "hit_rate": {p: totals[p] / count for p in policies},
        "lru_below_belady_share": F(lru_below, count),
        "mean_belady_gap": gap_sum / count,
    }


def edit_retention_census(n_chunks=4, capacity=2):
    """Edit chunk 0 at t=0, excursion over sequences of length L from the
    other chunks, return to 0: retained iff 0 still cached (LRU/FIFO same
    here since 0 is never touched during the excursion)."""
    out = {}
    for length in range(0, 9):
        kept = total = 0
        for seq in product(range(1, n_chunks), repeat=length):
            total += 1
            cache = [0]
            for c in seq:
                if c in cache:
                    cache.remove(c)
                    cache.append(c)
                else:
                    if len(cache) >= capacity:
                        cache.pop(0)
                    cache.append(c)
            if 0 in cache:
                kept += 1
        out[length] = F(kept, total)
    return out


# -------------------------------------------------------------------- gating
# score distributions: dict score -> probability mass (Fraction)
STATIC_SCORES = {0: F(1, 2), 1: F(3, 10), 2: F(3, 20), 3: F(1, 20)}
DYNAMIC_SCORES = {0: F(1, 20), 1: F(3, 20), 2: F(3, 10), 3: F(1, 2)}


def gate_rates(threshold, static=STATIC_SCORES, dynamic=DYNAMIC_SCORES):
    """Evolve a cell iff score >= threshold.
    Returns (false_evolve_rate_on_static, evolve_rate_on_dynamic)."""
    false_evolve = sum((p for s, p in static.items() if s >= threshold), F(0))
    true_evolve = sum((p for s, p in dynamic.items() if s >= threshold), F(0))
    return false_evolve, true_evolve


def plugin_iou(threshold, dynamic_cells=20, static_cells=80,
               static=STATIC_SCORES, dynamic=DYNAMIC_SCORES):
    """Plug-in (ratio of expected counts) IoU of the evolved region vs the
    true dynamic region after one off-screen step."""
    fe, te = gate_rates(threshold, static, dynamic)
    tp = dynamic_cells * te
    fp = static_cells * fe
    fn = dynamic_cells * (1 - te)
    return tp / (tp + fp + fn)


def drift_after_steps(flip_prob, steps):
    """A static cell toggled with prob q each off-screen step (false evolve
    flips it; a second false evolve may flip it back).  P(changed vs start)
    = (1 - (1-2q)^T)/2."""
    return (1 - (1 - 2 * flip_prob) ** steps) / 2


def dynamic_lag_iou(evolve_rate, steps, dynamic_cells=20):
    """A dynamic object should move to a disjoint cell set each step; the
    model moves it only when the gate fires.  After T steps the model object
    has moved Binomial(T, te) steps; IoU vs truth is 1 only if it moved
    exactly T steps (disjoint otherwise) -- plug-in expectation of IoU."""
    from math import comb
    te = evolve_rate
    p_exact = te ** steps
    return p_exact  # IoU 1 with this prob, 0 otherwise (disjoint sets)


def revisit_mismatch(static_cells, dynamic_cells, edits_lost,
                     false_evolve, steps, dynamic_moved=True):
    """Fraction of the return view differing from the ORIGINAL snapshot.
    Correct dynamic evolution also counts as mismatch vs a frozen reference:
    the metric confound.  edits_lost counts edited cells reverted."""
    total = static_cells + dynamic_cells
    static_changed = static_cells * drift_after_steps(false_evolve, steps)
    dynamic_changed = F(dynamic_cells) if dynamic_moved else F(0)
    return (static_changed + dynamic_changed + edits_lost) / total


# ---------------------------------------------------------------------- seam
def seam_match_prob(border_cells, match_per_cell):
    """P(all border cells agree across a chunk seam)."""
    return match_per_cell ** border_cells


def independent_match_prob(type_probs):
    """Two independent generations agree on a cell with prob sum p_i^2."""
    return sum((p * p for p in type_probs), F(0))


# ----------------------------------------------------------------- aliasing
def aliasing_pairs(positions, window):
    """Bounded rollout coordinates modulo `window`: share of position pairs
    (x<y) that alias to the same slot."""
    total = same = 0
    for x in range(positions):
        for y in range(x + 1, positions):
            total += 1
            if x % window == y % window:
                same += 1
    return F(same, total) if total else F(0)


# ------------------------------------------------------------------ renderer
def flicker_prob(render_error):
    """Stateless renderer: each frame independently wrong w.p. e on a cell.
    Two frames of the SAME voxel map differ w.p. 2e(1-e)."""
    return 2 * render_error * (1 - render_error)


def stateful_drift(render_error, steps):
    """Stateful renderer carrying its own appearance state: error toggles
    w.p. e per frame, so P(wrong after T) = (1-(1-2e)^T)/2 -> 1/2."""
    return drift_after_steps(render_error, steps)


# -------------------------------------------------------------- edit conflict
def edit_conflict_census():
    """One cell, three writers in some order: user edit (value U), off-screen
    evolution (value E), regeneration from prior (value P).  Policies:
    last-writer-wins, user-priority (edit sticky), gate-priority (evolution
    wins over regen but not user).  Census over all 6 orderings: share where
    the final value is the user's edit."""
    from itertools import permutations
    writers = ("U", "E", "P")
    counts = {"last_writer": 0, "user_priority": 0, "gate_priority": 0}
    total = 0
    for order in permutations(writers):
        total += 1
        if order[-1] == "U":
            counts["last_writer"] += 1
        counts["user_priority"] += 1  # sticky edit always survives
        # gate priority: U beats E beats P regardless of order, but a regen
        # AFTER the edit with no gate check overwrites unless edit is in map;
        # model: final = U if U after P, else P (regen clobbers stale edit)
        if order.index("U") > order.index("P"):
            counts["gate_priority"] += 1
    return {k: F(v, total) for k, v in counts.items()}


# ------------------------------------------------------------------- storage
def storage_bits(n_chunks, cells_per_chunk, bits_per_cell, n_edits,
                 bits_per_edit, cache_capacity):
    """Dense explicit map vs sparse edit-delta over a regenerable prior vs
    bounded cache."""
    return {
        "dense_map": n_chunks * cells_per_chunk * bits_per_cell,
        "edit_delta": n_edits * bits_per_edit,
        "cache": cache_capacity * cells_per_chunk * bits_per_cell,
    }


def delta_breakeven_edits(n_chunks, cells_per_chunk, bits_per_cell,
                          bits_per_edit):
    """Edit count at which the delta stops being smaller than the dense map."""
    return F(n_chunks * cells_per_chunk * bits_per_cell, bits_per_edit)


def sparse_breakeven_density(bits_per_cell, bits_per_occupied):
    """Storing only occupied cells (position+type) beats dense iff occupancy
    density < bits_per_cell / bits_per_occupied."""
    return F(bits_per_cell, bits_per_occupied)


def revisit_breakeven(storage_cost_per_chunk, regen_penalty, hit_value=1):
    """Keep a chunk in the explicit map iff P(revisit) * penalty avoided
    exceeds storage cost: threshold revisit probability."""
    return F(storage_cost_per_chunk, regen_penalty * hit_value)


# --------------------------------------------------------------- gate census
def gate_census():
    """All (static, dynamic) score distributions on {0,1,2} with masses in
    quarters; how often the IoU-optimal threshold differs from the
    accuracy-optimal threshold, and how often no threshold beats both
    trivial gates (evolve-all / evolve-none) on IoU."""
    dists = []
    for a in range(5):
        for b in range(5 - a):
            c = 4 - a - b
            dists.append({0: F(a, 4), 1: F(b, 4), 2: F(c, 4)})
    total = iou_ne_acc = no_beat = 0
    for static in dists:
        for dynamic in dists:
            total += 1
            thresholds = (0, 1, 2, 3)
            ious = {t: plugin_iou(t, 20, 80, static, dynamic)
                    for t in thresholds}
            accs = {}
            for t in thresholds:
                fe, te = gate_rates(t, static, dynamic)
                accs[t] = (80 * (1 - fe) + 20 * te) / 100
            best_iou = max(ious.values())
            best_acc = max(accs.values())
            iou_arg = {t for t in thresholds if ious[t] == best_iou}
            acc_arg = {t for t in thresholds if accs[t] == best_acc}
            if not (iou_arg & acc_arg):
                iou_ne_acc += 1
            trivial = max(ious[0], ious[3])
            if best_iou <= trivial:
                no_beat += 1
    return {
        "total": total,
        "iou_opt_ne_acc_opt_share": F(iou_ne_acc, total),
        "no_threshold_beats_trivial_share": F(no_beat, total),
    }
