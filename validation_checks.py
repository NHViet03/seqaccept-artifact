"""Offline validation checks for the EASE 2027 submission (no LLM or Docker). Writes results/validation_checks.json.

1. Held-out 50/50 split-half on the near-eps arm: every candidate's recorded blocks (2,400 for the 60 re-measured
   candidates, 400 for the rest, 40 for shortcut candidates) are split 50/50 into disjoint label and replay halves:
   (a) 20 random splits x 10 replays per split = 200 replays per loop (same split shared across loops of a task);
   (b) one deterministic chronological 50/50 split (first half truth, second half pool), 200 replays per loop.
   Reports FAR, worst loop, loops and tasks whose one-sided 95% Clopper-Pearson lower bound exceeds alpha.
2. Direct post-pass failure probability P(fail | previous pass) against marginal failure rate in recorded seed order
   for Broken and near-eps candidates across natural, real-flaky and near-eps arms, with task-clustered 95% CIs; plus
   single-pass seed-order replay (no resampling, disjoint labels) on the near-eps and real-flaky arms.
3. Yamicache fallback FRR and cost under half refund and deflated wallets (phi_max in {0.25, 0.50}).
4. Recorded minutes per accept (serial and 8-parallel wall-clock, with calibration none and per loop) for SeqAccept, B4
   and Fixed-n Bonferroni-15 across all three arms.
5. Fixed block size (b = 32) detection probability and minimum regression size ell for p > 0.05 at N in {1000, 3000,
   10000}; derived cap schedule T(eps) across p0; pre-tuning (rho = 20, T = 800) full real-flaky row; minimum
   consecutive passes n_0 for Fixed-n Bonferroni-15 at eps = 0.05.

Usage: uv run python validation_checks.py
"""
import json
import math
import random
import sys
from functools import lru_cache, partial
from pathlib import Path
from statistics import mean

import replay
from deploy_checks import p0_blocks
from design_checks import corollary_rule
from extra_analyses import evaluate_rules, margin_labels
from intervals import ci, cp_lower
from near_eps_checks import near_rules
from rules import (Result, all_rules, bonferroni, derived_cap, fixed_n, fixed_spending, harmonic, naive_cs, peeking_cp,
                   seq_accept)

ALPHA = 0.05
eps_of = lambda ep: ep["p0"] + replay.MARGIN
task_of = lambda ep: ep["name"].split("-")[0]
load = lambda d, keep=lambda p: True: [replay.load_episode(p) for p in sorted(Path(d).glob("*.json")) if keep(p)]
RULE4 = ("B4 peeking Clopper-Pearson", "B5 naive confidence sequence", "B6 SeqAccept, no refund", "SeqAccept")


def full_blocks(ep, fix_id, extra_map=None):
    """All recorded block outcomes for fix_id in seed order (truth + pool, plus extra if present)."""
    fx = ep["fixes"][fix_id]
    base = fx["truth"] if len(fx["seeds"]) == len(fx["truth"]) else fx["truth"] + fx["pool"]
    extra = (extra_map or {}).get(task_of(ep), {}).get(fix_id, {}).get("extra", [])
    return list(base) + list(extra)


def split_half_neareps(near, extra_map, splits=20, reps_per_split=10, seed=2026):
    """Held-out 50/50 split-half replay on near-eps: random multi-split and fixed chronological split."""
    rule_keys = list(near_rules(near[0]).keys())
    rng = random.Random(seed)
    hits_multi = {n: [0] * len(near) for n in rule_keys}
    for sp in range(splits):
        cache, split_eps = {}, []
        for ep in near:
            t, nf = task_of(ep), {}
            for f, fx in ep["fixes"].items():
                key = (t, f)
                if key not in cache:
                    blks = full_blocks(ep, f, extra_map)
                    rng.shuffle(blks)
                    mid = len(blks) // 2
                    cache[key] = (blks[:mid], blks[mid:])
                tr, pl = cache[key]
                nf[f] = {**fx, "truth": tr, "pool": pl}
            split_eps.append({**ep, "fixes": nf})
        for i, ep in enumerate(split_eps):
            rs = near_rules(ep)
            for n in rule_keys:
                r = replay.replay(rs[n], ep, reps_per_split, seed=replay.episode_seed(ep, i) + 1000 * sp)
                hits_multi[n][i] += round(r["far"] * reps_per_split)

    # Fixed chronological 50/50 split: first half truth, second half pool (100% disjoint, no overlap across splits)
    fixed_eps = []
    for ep in near:
        nf = {}
        for f, fx in ep["fixes"].items():
            blks = full_blocks(ep, f, extra_map)
            mid = len(blks) // 2
            nf[f] = {**fx, "truth": blks[:mid], "pool": blks[mid:]}
        fixed_eps.append({**ep, "fixes": nf})
    tot_reps = splits * reps_per_split
    hits_fixed = {n: [0] * len(near) for n in rule_keys}
    for i, ep in enumerate(fixed_eps):
        rs = near_rules(ep)
        for n in rule_keys:
            r = replay.replay(rs[n], ep, tot_reps, seed=replay.episode_seed(ep, i))
            hits_fixed[n][i] = round(r["far"] * tot_reps)

    def summarize_hits(hits_map):
        out = {}
        for n, ks in hits_map.items():
            fars = [k / tot_reps for k in ks]
            by_t = {}
            for ep, k in zip(near, ks):
                t = task_of(ep)
                a, b = by_t.get(t, (0, 0))
                by_t[t] = (a + k, b + tot_reps)
            per_task = {t: a / b for t, (a, b) in sorted(by_t.items())}
            tasks_lower = {t: cp_lower(a, b) for t, (a, b) in sorted(by_t.items())}
            out[n] = {
                "far": mean(fars),
                "worst_loop": max(fars),
                "worst_loop_upper": replay.cp_upper(max(ks), tot_reps),
                "loops_above_alpha": sum(f > ALPHA for f in fars),
                "loops_lower_above": sum(cp_lower(k, tot_reps) > ALPHA for k in ks),
                "tasks_lower_above": sum(v > ALPHA for v in tasks_lower.values()),
                "per_task": per_task,
                "tasks_lower": tasks_lower,
                "reps": tot_reps,
            }
        return out

    return {"splits": splits, "reps_per_split": reps_per_split, "total_reps": tot_reps,
            "multi_split": summarize_hits(hits_multi), "fixed_split": summarize_hits(hits_fixed)}


def post_pass_rate(episodes, extra_map=None, mode="broken"):
    """Candidate-level P(Y_{i+1}=1 | Y_i=0) minus marginal P(Y=1) in recorded seed order, with task-clustered CI."""
    diffs, tasks_c, pps, margs = [], [], [], []
    below_eps = 0
    seen = set()
    for ep in episodes:
        t, e = task_of(ep), eps_of(ep)
        for f, fx in ep["fixes"].items():
            if (t, f) in seen:
                continue
            seen.add((t, f))
            if len(fx["seeds"]) == len(fx["truth"]):
                continue  # skip 40-block shortcut (fails >= 75%, far from eps)
            seq = full_blocks(ep, f, extra_map)
            marg = mean(seq)
            if mode == "broken" and not (marg > e):
                continue
            if mode == "near" and not (e < marg <= e + 0.05):
                continue
            after_pass = [seq[k + 1] for k in range(len(seq) - 1) if seq[k] == 0]
            if len(after_pass) < 10:
                continue
            pp = mean(after_pass)
            diffs.append(pp - marg)
            pps.append(pp)
            margs.append(marg)
            tasks_c.append(t)
            if pp < e:
                below_eps += 1
    c_task = ci(diffs, tasks_c) if len(set(tasks_c)) > 1 else [min(diffs), max(diffs)]
    return {"candidates": len(diffs), "tasks": len(set(tasks_c)), "mean_pp": mean(pps), "mean_marg": mean(margs),
            "mean_diff": mean(diffs), "ci_task": c_task, "min_diff": min(diffs), "below_eps": below_eps}


def seed_order_once(episodes, extra_map=None, max_blocks=None):
    """Single-pass replay in recorded seed order (no resampling), scored on disjoint labels."""
    out = {}
    for name in RULE4:
        far_hits = accepts = wraps = 0
        for ep in episodes:
            e = eps_of(ep)
            labs, pools = [], []
            for f in ep["stream"]:
                fx = ep["fixes"][f]
                if extra_map and task_of(ep) in extra_map and f in extra_map[task_of(ep)]:
                    blks = full_blocks(ep, f, extra_map)
                    mid = len(blks) // 2
                    tr, pl = blks[:mid], blks[mid:]
                else:
                    tr, pl = fx["truth"], fx["pool"]
                r = mean(tr)
                labs.append("correct" if r < ep["p0"] + 0.01 else "broken" if r > e else "marginal")
                pools.append(pl)
            pos = [0] * len(pools)

            def block(j):
                nonlocal wraps
                if pos[j] == len(pools[j]):
                    wraps += 1
                y = pools[j][pos[j] % len(pools[j])]
                pos[j] += 1
                return y

            if max_blocks is None:
                rule = all_rules(eps=e)[name]
            else:
                rule = {
                    "B4 peeking Clopper-Pearson": partial(peeking_cp, eps=e, max_blocks=max_blocks),
                    "B5 naive confidence sequence": partial(naive_cs, eps=e, max_blocks=max_blocks),
                    "B6 SeqAccept, no refund": partial(seq_accept, eps=e, refund=False, max_blocks=max_blocks),
                    "SeqAccept": partial(seq_accept, eps=e, max_blocks=max_blocks),
                }[name]
            res = rule(len(pools), block)
            if res.accepted is not None:
                accepts += 1
                if labs[res.accepted] == "broken":
                    far_hits += 1
        out[name] = {"broken": far_hits, "loops": len(episodes), "far": far_hits / len(episodes),
                     "accepts": accepts, "wraps": wraps}
    return out


def yamicache_fallback(flaky):
    """Fallback FRR and blocks per accept on yamicache (the one task that fails the serial-vs-parallel gate)."""
    yam = [ep for ep in flaky if ep["name"].startswith("yamicache@")]
    variants = {
        "default": lambda ep: partial(seq_accept, eps=eps_of(ep)),
        "half_refund": lambda ep: partial(seq_accept, eps=eps_of(ep), refund=0.5),
        "deflated_025": lambda ep: partial(seq_accept, eps=eps_of(ep) * 0.75),
        "deflated_050": lambda ep: partial(seq_accept, eps=eps_of(ep) * 0.50),
    }
    out = {"loops": len(yam), "p0": yam[0]["p0"], "eps": eps_of(yam[0])}
    for k, fn in variants.items():
        rs = [replay.replay(fn(ep), ep, replay.REPS, seed=replay.episode_seed(ep, i)) for i, ep in enumerate(yam)]
        s = replay.summarize(rs, yam)
        out[k] = {"far": s["far"], "frr": s["frr"], "blocks_per_accept": s["blocks_per_accept"],
                  "accepts": sum(r["accepts"] for r in rs), "runs": sum(r["reps"] for r in rs)}
    return out


def minutes_table(natural, near, flaky):
    """Serial and 8-parallel wall-clock minutes per accept (no calibration and per-loop calibration)."""
    dc = json.loads(Path("results/deploy_checks.json").read_text())["deployment"]
    out = {}
    for arm, eps_l in (("natural", natural), ("neareps", near), ("realflaky", flaky)):
        secs = mean(min(x, replay.CAP_SECONDS) for ep in eps_l for f in ep["fixes"].values() for x in f.get("seconds", []))
        out[arm] = {"mean_block_sec": secs}
        for k in ("default", "B4", "fixedn15"):
            v = dc[arm][k]
            b0, b1 = v["blocks_per_accept"], v["bpa_loop"]
            out[arm][k] = {
                "serial_none": b0 * secs / 60,
                "par8_none": b0 * secs / 8 / 60,
                "serial_loop": b1 * secs / 60,
                "par8_loop": b1 * secs / 8 / 60,
            }
    return out


def fixed_block_detection(b=32, eps=0.05):
    """Hit probability and minimum regression size ell for a fixed 32-test block cap to exceed eps."""
    def hit(N, ell):
        q = 1.0
        for i in range(b):
            q *= (N - ell - i) / (N - i)
        return 1.0 - q

    out = {"b": b, "eps": eps, "suites": {}}
    for N in (1000, 3000, 10000):
        min_ell = next(l for l in range(1, N + 1) if hit(N, l) > eps)
        out["suites"][str(N)] = {"p_ell1": hit(N, 1), "p_ell2": hit(N, 2), "p_ell3": hit(N, 3), "min_ell": min_ell}
    return out


def realflaky_old_defaults(flaky):
    """Pre-tuning defaults (rho = 20, T = 800) full row on the real-flaky arm (for Table rfmain)."""
    rs = evaluate_rules(flaky, lambda ep: {
        "SeqAccept_old": partial(seq_accept, eps=eps_of(ep), reject_at=20, max_blocks=800),
    }, reps=replay.REPS)["SeqAccept_old"]
    s = replay.summarize(rs, flaky)
    hi = [i for i, ep in enumerate(flaky) if ep["p0"] >= 0.2]
    fars = [r["far"] for r in rs]
    return {
        "far": s["far"],
        "far_ci_repo": ci(fars, [ep.get("repo", "?") for ep in flaky]),
        "frr": s["frr"],
        "frr_high": replay.summarize([rs[i] for i in hi], [flaky[i] for i in hi])["frr"],
        "blocks_per_accept": s["blocks_per_accept"],
        "blocks_per_loop": sum(r["blocks"] for r in rs) / sum(r["reps"] for r in rs),
    }


def cap_schedule():
    """Derived block cap T(eps) across baseline rates p0, plus eps = 0.109 (delta from Corollary 4.3)."""
    p0s = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
    return {
        "by_p0": {f"{p0:.2f}": {"eps": round(p0 + 0.05, 4), "T": derived_cap(round(p0 + 0.05, 4))} for p0 in p0s},
        "delta_0109": derived_cap(0.109),
        "fixn15_min_passes_005": math.ceil(math.log(ALPHA / 15) / math.log(1 - 0.05)),
    }


def _binom_cdf_log(k, m, prob):
    if k < 0:
        return 0.0
    if k >= m:
        return 1.0
    lc = math.lgamma(m + 1)
    lp, lq = math.log(prob), math.log1p(-prob)
    return sum(math.exp(lc - math.lgamma(i + 1) - math.lgamma(m - i + 1) + i * lp + (m - i) * lq) for i in range(k + 1))


@lru_cache(maxsize=None)
def _critical_exact(m, eps, alpha):
    lo, hi = -1, m
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _binom_cdf_log(mid, m, eps) <= alpha:
            lo = mid
        else:
            hi = mid - 1
    return lo


@lru_cache(maxsize=None)
def _power_m_exact(alpha_j, eps, prob, power=0.9):
    lo = math.ceil(math.log(alpha_j) / math.log(1 - eps))
    hi = lo
    while True:
        k = _critical_exact(hi, eps, alpha_j)
        if k >= 0 and _binom_cdf_log(k, hi, prob) >= power:
            break
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        k = _critical_exact(mid, eps, alpha_j)
        if k >= 0 and _binom_cdf_log(k, mid, prob) >= power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def fixed_power_exact(n, block, cap, eps, prob):
    """Exact log-space fixed-sample Bonferroni sized for 90% acceptance at prob (handles large m without overflow)."""
    alpha_j = ALPHA / cap
    m = _power_m_exact(alpha_j, eps, prob)
    crit = _critical_exact(m, eps, alpha_j)
    blocks = 0
    for j in range(min(n, cap)):
        fails = 0
        for _ in range(m):
            fails += block(j)
            blocks += 1
            if fails > crit:
                break
        if fails <= crit:
            return Result(j, blocks)
    return Result(None, blocks)


def realflaky_fixed_power(flaky, caps=(15, 100)):
    """Power-sized Fixed-n Bonferroni (power 0.9 at p0 + 0.01) on the real-flaky arm (E17-D)."""
    out = {}
    hi = [i for i, ep in enumerate(flaky) if ep["p0"] >= 0.2]
    for cap in caps:
        rs = evaluate_rules(
            flaky,
            lambda ep, cap=cap: {"fp": partial(fixed_power_exact, cap=cap, eps=eps_of(ep), prob=ep["p0"] + 0.01)},
            reps=replay.REPS,
        )["fp"]
        s = replay.summarize(rs, flaky)
        frr_hi = replay.summarize([rs[i] for i in hi], [flaky[i] for i in hi])["frr"]
        acc = sum(r["accepts"] for r in rs)
        calib = sum(p0_blocks(ep) * r["reps"] for ep, r in zip(flaky, rs))
        ms = sorted({_power_m_exact(ALPHA / cap, eps_of(ep), ep["p0"] + 0.01) for ep in flaky})
        out[str(cap)] = {
            "far": s["far"],
            "frr": s["frr"],
            "frr_high": frr_hi,
            "blocks_per_accept": s["blocks_per_accept"],
            "bpa_loop": (sum(r["blocks"] for r in rs) + calib) / acc if acc else None,
            "m_min": ms[0],
            "m_max": ms[-1],
        }
    return out


def abstention_load(flaky):
    """Abstention share across all real-flaky loops, FRR, and mean candidates handed to review per abstaining loop."""
    configs = {
        "default": lambda ep: partial(seq_accept, eps=eps_of(ep)),
        "default_a04": lambda ep: partial(seq_accept, alpha=0.04, eps=eps_of(ep)),
        "total05": lambda ep: partial(
            seq_accept, alpha=0.04, eps=cp_lower(round(ep["p0"] * p0_blocks(ep)), p0_blocks(ep), 0.01) + replay.MARGIN
        ),
    }
    hi = [i for i, ep in enumerate(flaky) if ep["p0"] >= 0.2]
    out = {}
    for tag, fn in configs.items():
        rs = evaluate_rules(flaky, lambda ep, fn=fn: {"r": fn(ep)}, reps=replay.REPS, labels_of=margin_labels(replay.MARGIN))["r"]
        tot_runs = sum(r["reps"] for r in rs)
        tot_acc = sum(r["accepts"] for r in rs)
        cands_all = [len(ep["stream"]) for ep, r in zip(flaky, rs) for _ in range(r["reps"] - r["accepts"])]
        cands_corr = [len(ep["stream"]) for ep, r in zip(flaky, rs) if "correct" in replay.labels(ep)
                      for _ in range(r["reps"] - r["accepts"])]
        s = replay.summarize(rs, flaky)
        hi_s = replay.summarize([rs[i] for i in hi], [flaky[i] for i in hi])
        out[tag] = {
            "abstain_all": 1.0 - tot_acc / tot_runs,
            "frr": s["frr"],
            "frr_high": hi_s["frr"],
            "mean_cands_abstain": mean(cands_all) if cands_all else 0.0,
            "mean_cands_corr_abstain": mean(cands_corr) if cands_corr else 0.0,
        }
    return out


def candidate_ledger(natural, flaky, near, extra_map):
    """Reconciled distinct and per-loop candidate counts across arms (E17-G)."""
    def arm_counts(eps_list, em=None):
        dist_all, dist_b, dist_b_n3, dist_b_n5 = set(), set(), set(), set()
        per_loop_b = per_loop_n3 = 0
        for ep in eps_list:
            t, e = task_of(ep), eps_of(ep)
            seen_ep = set()
            for f, lab in zip(ep["stream"], replay.labels(ep)):
                r200 = mean(ep["fixes"][f]["truth"])
                dist_all.add((t, f))
                if lab == "broken":
                    dist_b.add((t, f))
                    if r200 <= e + 0.03:
                        dist_b_n3.add((t, f))
                    if r200 <= e + 0.05:
                        dist_b_n5.add((t, f))
                    if f not in seen_ep:
                        seen_ep.add(f)
                        per_loop_b += 1
                        if r200 <= e + 0.03:
                            per_loop_n3 += 1
        res = {
            "distinct_all": len(dist_all),
            "distinct_broken_200": len(dist_b),
            "distinct_near3_200": len(dist_b_n3),
            "distinct_near5_200": len(dist_b_n5),
            "per_loop_broken_200": per_loop_b,
            "per_loop_near3_200": per_loop_n3,
        }
        if em is not None:
            dist_b2400 = set()
            for ep in eps_list:
                t, e = task_of(ep), eps_of(ep)
                for f in ep["stream"]:
                    if mean(full_blocks(ep, f, em)) > e:
                        dist_b2400.add((t, f))
            res["remeasured_pm3"] = sum(len(v) for v in em.values())
            res["distinct_broken_2400"] = len(dist_b2400)
        return res

    return {
        "natural": arm_counts(natural),
        "realflaky": arm_counts(flaky),
        "neareps": arm_counts(near, extra_map),
        "task_exact_ci_1_of_3": [cp_lower(1, 3, 0.025), replay.cp_upper(1, 3, 0.025)],
        "task_exact_ci_2_of_3": [cp_lower(2, 3, 0.025), replay.cp_upper(2, 3, 0.025)],
        "task_exact_ci_0_of_3": [0.0, replay.cp_upper(0, 3, 0.025)],
        "gate_gap_margin_95": 1.96 * math.sqrt(2 * 0.2 * 0.8 / 400),
        "gate_gap_upper_95": 1.645 * math.sqrt(2 * 0.2 * 0.8 / 400),
    }


def streak_and_trend(episodes, extra_map=None, mode="near"):
    """Post-streak (k=5, 10 consecutive passes) failure rate minus marginal rate and seed-index half-split trend."""
    seen = set()
    s5_diffs, s10_diffs, trend_diffs = [], [], []
    s5_below = s10_below = neg_sig = n_trend = 0
    for ep in episodes:
        t, e = task_of(ep), eps_of(ep)
        for f, fx in ep["fixes"].items():
            if (t, f) in seen:
                continue
            seen.add((t, f))
            if len(fx["seeds"]) == len(fx["truth"]):
                continue
            seq = full_blocks(ep, f, extra_map)
            marg = mean(seq)
            if mode == "broken" and not (marg > e):
                continue
            if mode == "near" and not (e < marg <= e + 0.05):
                continue
            for k, lst, tag in ((5, s5_diffs, "5"), (10, s10_diffs, "10")):
                after = [seq[i] for i in range(k, len(seq)) if all(seq[i - j] == 0 for j in range(1, k + 1))]
                if len(after) >= 20:
                    r = mean(after)
                    lst.append(r - marg)
                    if r < e:
                        if tag == "5":
                            s5_below += 1
                        else:
                            s10_below += 1
            mid = len(seq) // 2
            h1, h2 = seq[:mid], seq[mid:]
            p1, p2, pb = mean(h1), mean(h2), mean(seq)
            trend_diffs.append(p2 - p1)
            se = math.sqrt(pb * (1 - pb) * (1 / len(h1) + 1 / len(h2)))
            n_trend += 1
            if se > 0 and (p2 - p1) / se < -1.96:
                neg_sig += 1
    return {
        "n_trend": n_trend,
        "post5_n": len(s5_diffs),
        "post5_mean_diff": mean(s5_diffs) if s5_diffs else 0.0,
        "post5_below_eps": s5_below,
        "post10_n": len(s10_diffs),
        "post10_mean_diff": mean(s10_diffs) if s10_diffs else 0.0,
        "post10_below_eps": s10_below,
        "trend_mean_diff": mean(trend_diffs) if trend_diffs else 0.0,
        "trend_neg_sig": neg_sig,
    }


def lcb_pool_check(near, flaky):
    """Verify truth-vs-pool label straddling on Corollary 4.3(a) rows (E18-E)."""
    pool_labs = lambda delta: lambda ep: [
        "correct" if mean(ep["fixes"][f]["pool"]) < ep["p0"] + 0.01
        else "broken" if mean(ep["fixes"][f]["pool"]) > ep["p0"] + delta else "marginal"
        for f in ep["stream"]
    ]
    d10, r10 = corollary_rule(400, 0.05, 0.05)
    ne_tr = evaluate_rules(near, r10, reps=replay.NEAR_REPS, labels_of=margin_labels(d10))["cor"]
    ne_pl = evaluate_rules(near, r10, reps=replay.NEAR_REPS, labels_of=pool_labs(d10))["cor"]
    d05, r05 = corollary_rule(400, 0.04, 0.01)
    rf_tr = evaluate_rules(flaky, r05, reps=replay.REPS, labels_of=margin_labels(d05))["cor"]
    rf_pl = evaluate_rules(flaky, r05, reps=replay.REPS, labels_of=pool_labs(d05))["cor"]
    return {
        "neareps_lcb10": {
            "delta": d10,
            "truth_far": mean(r["far"] for r in ne_tr),
            "truth_worst": max(r["far"] for r in ne_tr),
            "truth_loops_above_level": sum(r["far"] > 0.10 for r in ne_tr),
            "pool_far": mean(r["far"] for r in ne_pl),
            "pool_worst": max(r["far"] for r in ne_pl),
        },
        "realflaky_lcb05plus": {
            "delta": d05,
            "truth_far": mean(r["far"] for r in rf_tr),
            "truth_worst": max(r["far"] for r in rf_tr),
            "pool_far": mean(r["far"] for r in rf_pl),
            "pool_worst": max(r["far"] for r in rf_pl),
        },
    }


def yamicache_lb():
    """Conditional one-sided 95% Clopper-Pearson lower bounds on yamicache (160 replays, E18-B / R2-06)."""
    wt = json.loads(Path("results/checks.json").read_text())["realflaky_broken_loops"]
    out = {}
    for name in RULE4:
        far = wt[name]["worst_far"]
        k = round(far * 160)
        lb = cp_lower(k, 160)
        out[name] = {"k": k, "n": 160, "far": far, "lower": lb, "exceeds_alpha": lb > ALPHA}
    return out


if __name__ == "__main__":
    episodes = load("episodes", lambda p: not replay.excluded(p))
    natural = [ep for ep in episodes if ep.get("flakiness", "natural") == "natural"]
    flaky = load("episodes_flaky", lambda p: not replay.excluded(p))
    near = load("episodes_neareps")
    ne_truth = json.loads(Path("results/neareps_truth.json").read_text())
    path = Path("results/validation_checks.json")
    out = json.loads(path.read_text()) if "--extend" in sys.argv and path.exists() else {}

    if "neareps_heldout" not in out:
        print("1. held-out 50/50 split-half on near-eps")
        out["neareps_heldout"] = split_half_neareps(near, ne_truth)
    if "post_pass" not in out:
        print("2. post-pass failure rate & single-pass seed-order replay")
        out["post_pass"] = {
            "natural_broken": post_pass_rate(natural, None, "broken"),
            "realflaky_broken": post_pass_rate(flaky, None, "broken"),
            "realflaky_near": post_pass_rate(flaky, None, "near"),
            "neareps_broken": post_pass_rate(near, ne_truth, "broken"),
            "neareps_near": post_pass_rate(near, ne_truth, "near"),
        }
        out["seed_order"] = {
            "neareps": seed_order_once(near, ne_truth),
            "realflaky_cap200": seed_order_once(flaky, None, max_blocks=200),
            "realflaky_derived": seed_order_once(flaky, None, max_blocks=None),
        }
    if "yamicache_fallback" not in out:
        print("3. yamicache fallback FRR and cost")
        out["yamicache_fallback"] = yamicache_fallback(flaky)
    if "minutes" not in out:
        print("4. minutes per accept (serial and 8-parallel)")
        out["minutes"] = minutes_table(natural, near, flaky)
    if "fixed_b32" not in out:
        print("5. fixed block size b=32, realflaky pre-tuning row, cap schedule")
        out["fixed_b32"] = fixed_block_detection()
        out["realflaky_old"] = realflaky_old_defaults(flaky)
        out["cap_schedule"] = cap_schedule()

    print("6. power-sized Fixed-n Bonferroni on real-flaky")
    out["realflaky_fixed_power"] = realflaky_fixed_power(flaky)
    print("   " + json.dumps(out["realflaky_fixed_power"]))

    print("7. abstention share and candidate review load on real-flaky")
    out["abstention_load"] = abstention_load(flaky)
    print("   " + json.dumps(out["abstention_load"]))

    print("8. candidate count ledger, task exact CIs, gate gap bound")
    out["ledger"] = candidate_ledger(natural, flaky, near, ne_truth)
    print("   " + json.dumps(out["ledger"]))

    print("9. post-streak (k=5,10) & seed-index trend, L+delta pool check, yamicache LB")
    out["streak_trend"] = {
        "neareps_near": streak_and_trend(near, ne_truth, "near"),
        "realflaky_broken": streak_and_trend(flaky, None, "broken"),
        "natural_broken": streak_and_trend(natural, None, "broken"),
    }
    out["lcb_pool"] = lcb_pool_check(near, flaky)
    out["yamicache_lb"] = yamicache_lb()
    print("   streak_trend:", json.dumps(out["streak_trend"]))
    print("   lcb_pool:", json.dumps(out["lcb_pool"]))
    print("   yamicache_lb:", json.dumps(out["yamicache_lb"]))

    path.write_text(json.dumps(out, indent=1))
    print("saved results/validation_checks.json")
