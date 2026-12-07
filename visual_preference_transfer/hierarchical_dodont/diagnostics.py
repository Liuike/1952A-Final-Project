"""Gate 2 Cross-Embodiment Shared Manifold Diagnostics.

Provides strictly separated evaluation modes:
  - 'source_val': offline validation on source-val embodiments.
  - 'locked_target_audit': read-only post-lock audit on held-out target embodiments
    against a pinned frozen knowledge package (never feeds back into training).

Implements locked, reproducible query/gallery cross-embodiment retrieval, exact
chance computation (1 / K_present), frozen phase classification accuracy,
same-phase preference pair accuracy & Kendall tau, and balanced linear
embodiment-ID leakage probe.
"""

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hierarchical_dodont.dataset import (
    IDX_TO_PHASE,
    PHASES,
    MotionWindow,
    PreferencePair,
)
from hierarchical_dodont.knowledge_package import FrozenKnowledgePackage
from hierarchical_dodont.preferences import encode_windows_frozen


def _kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Kendall's tau-b without requiring scipy."""
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    b = np.asarray(y, dtype=np.float64).reshape(-1)
    n = a.size
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    ties_a = 0
    ties_b = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[i] - a[j]
            db = b[i] - b[j]
            if da == 0.0 and db == 0.0:
                continue
            elif da == 0.0:
                ties_a += 1
            elif db == 0.0:
                ties_b += 1
            elif da * db > 0.0:
                concordant += 1
            else:
                discordant += 1
    denom = np.sqrt(float((concordant + discordant + ties_a) * (concordant + discordant + ties_b)))
    if denom <= 0.0:
        return 0.0
    return float((concordant - discordant) / denom)


def _cross_embodiment_retrieval(
    embeddings: np.ndarray,
    windows: Sequence[MotionWindow],
) -> Dict[str, Any]:
    """Locked query/gallery retrieval: query from non-nominal embodiments, gallery from other embodiments.

    For each clean-phase query window i, gallery consists strictly of all clean-phase
    windows j from DIFFERENT embodiments (emb_j != emb_i). Evaluates whether top-1 /
    top-5 cosine neighbors match the query's phase label.
    """
    clean_idx = [i for i, w in enumerate(windows) if w.phase_idx >= 0]
    if len(clean_idx) < 2:
        return {
            "num_queries": 0,
            "present_phases": [],
            "chance_top1": 1.0,
            "top1_phase_acc": 0.0,
            "top5_phase_acc": 0.0,
            "paired_top1_exact": 0.0,
        }

    embs = embeddings[clean_idx]
    norms = np.maximum(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8)
    embs_norm = embs / norms
    sim = embs_norm @ embs_norm.T

    phases = np.asarray([windows[i].phase_idx for i in clean_idx], dtype=np.int64)
    emb_names = [windows[i].embodiment_name for i in clean_idx]
    groups = [windows[i].paired_group_id for i in clean_idx]

    present_phase_ids = sorted(set(int(p) for p in phases))
    chance_top1 = 1.0 / float(max(1, len(present_phase_ids)))

    top1_hits = 0
    top5_hits = 0
    exact_hits = 0
    exact_total = 0
    valid_queries = 0

    for q in range(len(clean_idx)):
        gallery = [g for g in range(len(clean_idx)) if emb_names[g] != emb_names[q]]
        if not gallery:
            continue
        valid_queries += 1
        g_arr = np.asarray(gallery, dtype=np.int64)
        g_sims = sim[q, g_arr]
        order = g_arr[np.argsort(g_sims)[::-1]]
        if phases[order[0]] == phases[q]:
            top1_hits += 1
        top5 = order[: min(5, order.size)]
        if np.any(phases[top5] == phases[q]):
            top5_hits += 1

        # Also measure exact cross-embodiment paired-slice retrieval when partner exists
        if any(groups[g] == groups[q] for g in gallery):
            exact_total += 1
            if groups[order[0]] == groups[q]:
                exact_hits += 1

    return {
        "num_queries": valid_queries,
        "present_phases": [IDX_TO_PHASE[p] for p in present_phase_ids],
        "chance_top1": chance_top1,
        "top1_phase_acc": float(top1_hits / max(1, valid_queries)),
        "top5_phase_acc": float(top5_hits / max(1, valid_queries)),
        "paired_top1_exact": float(exact_hits / max(1, exact_total)) if exact_total else 0.0,
    }


def _embodiment_leakage_probe(
    embeddings: np.ndarray,
    windows: Sequence[MotionWindow],
    seed: int = 17,
) -> Dict[str, Any]:
    """Balanced linear probe predicting embodiment ID from frozen h (lower = better invariance).

    Splits by non-overlapping clip blocks (episode_id, start_step // 50) so adjacent
    sliding windows and retargeted copies do not straddle probe train/test sets.
    Reports probe_ran=False and probe_test_acc=None whenever insufficient data
    prevents training/evaluating the probe (never fabricating chance as accuracy).
    """
    clean_idx = [i for i, w in enumerate(windows) if w.phase_idx >= 0]
    emb_list = sorted(set(windows[i].embodiment_name for i in clean_idx))
    num_embs = len(emb_list)
    if num_embs < 2:
        return {
            "num_embodiments": num_embs,
            "embodiments": emb_list,
            "chance": 1.0,
            "probe_ran": False,
            "train_samples": 0,
            "test_samples": 0,
            "probe_test_acc": None,
        }

    emb_to_id = {name: idx for idx, name in enumerate(emb_list)}
    rng = np.random.RandomState(seed)

    # Group by non-overlapping temporal blocks so retargeted copies stay in same split
    block_ids = sorted(
        set((windows[i].episode_id, windows[i].start_step // 50) for i in clean_idx)
    )
    rng.shuffle(block_ids)
    n_train_blocks = max(1, int(round(0.7 * len(block_ids))))
    if len(block_ids) >= 2:
        n_train_blocks = min(n_train_blocks, len(block_ids) - 1)
    train_blocks = set(block_ids[:n_train_blocks])

    train_by_emb: Dict[int, List[int]] = {i: [] for i in range(num_embs)}
    test_by_emb: Dict[int, List[int]] = {i: [] for i in range(num_embs)}
    for idx in clean_idx:
        blk = (windows[idx].episode_id, windows[idx].start_step // 50)
        eid = emb_to_id[windows[idx].embodiment_name]
        if blk in train_blocks:
            train_by_emb[eid].append(idx)
        else:
            test_by_emb[eid].append(idx)

    min_tr = min(len(v) for v in train_by_emb.values())
    min_te = min(len(v) for v in test_by_emb.values())
    if min_tr < 2 or min_te < 1:
        return {
            "num_embodiments": num_embs,
            "embodiments": emb_list,
            "chance": 1.0 / float(num_embs),
            "probe_ran": False,
            "train_samples": int(min_tr * num_embs),
            "test_samples": int(min_te * num_embs),
            "probe_test_acc": None,
        }

    train_idx: List[int] = []
    test_idx: List[int] = []
    for eid in range(num_embs):
        tr_pool = list(train_by_emb[eid])
        te_pool = list(test_by_emb[eid])
        rng.shuffle(tr_pool)
        rng.shuffle(te_pool)
        train_idx.extend(tr_pool[:min_tr])
        test_idx.extend(te_pool[:min_te])

    x_tr = torch.from_numpy(embeddings[train_idx]).float()
    y_tr = torch.tensor(
        [emb_to_id[windows[i].embodiment_name] for i in train_idx], dtype=torch.long
    )
    x_te = torch.from_numpy(embeddings[test_idx]).float()
    y_te = torch.tensor(
        [emb_to_id[windows[i].embodiment_name] for i in test_idx], dtype=torch.long
    )

    with torch.enable_grad():
        torch.manual_seed(seed)
        probe = nn.Linear(embeddings.shape[1], num_embs)
        opt = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-3)
        for _ in range(150):
            opt.zero_grad()
            loss = F.cross_entropy(probe(x_tr), y_tr)
            loss.backward()
            opt.step()

    with torch.no_grad():
        preds = probe(x_te).argmax(dim=-1)
        acc = float((preds == y_te).float().mean().item())
    return {
        "num_embodiments": num_embs,
        "embodiments": emb_list,
        "chance": 1.0 / float(num_embs),
        "probe_ran": True,
        "train_samples": len(train_idx),
        "test_samples": len(test_idx),
        "probe_test_acc": acc,
    }


def run_gate2_diagnostics(
    package: FrozenKnowledgePackage,
    windows: Sequence[MotionWindow],
    bt_pairs: Sequence[PreferencePair],
    split_label: str,
    preference_source: str,
    seed: int = 17,
) -> Dict[str, Any]:
    """Run Gate 2 shared-manifold diagnostics on a split using the frozen package."""
    package.verify_frozen()
    dev = package.device

    with torch.no_grad():
        h_all = encode_windows_frozen(package.manifold, windows, package.normalizer, dev)
        h_mean = h_all.mean(dim=1).cpu().numpy()

        # 1. Cross-embodiment retrieval
        retrieval = _cross_embodiment_retrieval(h_mean, windows)

        # 2. Frozen phase classification accuracy
        clean_idx = [i for i, w in enumerate(windows) if w.phase_idx >= 0]
        if clean_idx:
            probs = package.stage_classifier.predict_probs(h_all[clean_idx])
            preds = probs.argmax(dim=-1).cpu().numpy()
            y_true = np.asarray([windows[i].phase_idx for i in clean_idx], dtype=np.int64)
            phase_acc = float(np.mean(preds == y_true))
        else:
            phase_acc = float("nan")

        # 3. Same-phase preference pair accuracy & pairwise Kendall tau computed directly
        #    from bt_pairs (human or proxy evidence), with kinematic proxy tau logged separately.
        utils = package.experts.window_utilities(h_all)["phase_scores"].cpu().numpy()

    pair_concordant = 0
    pair_discordant = 0
    pair_ties_model = 0
    pair_total = 0
    proxy_taus: List[float] = []
    per_phase_pref: Dict[str, Dict[str, Any]] = {}

    for k, pname in enumerate(PHASES):
        k_pairs = [p for p in bt_pairs if p.phase_idx == k and p.label != 0.5]
        k_wins = [i for i, w in enumerate(windows) if w.phase_idx == k]
        k_proxy_tau = (
            _kendall_tau_b(
                utils[k_wins, k],
                np.asarray([windows[i].quality_score for i in k_wins]),
            )
            if len(k_wins) >= 2
            else None
        )
        conc_k = 0
        disc_k = 0
        tie_k = 0
        for p in k_pairs:
            diff = float(utils[p.idx_a, k] - utils[p.idx_b, k])
            if abs(diff) <= 1e-12:
                tie_k += 1
            elif (diff > 0.0) == (p.label > 0.5):
                conc_k += 1
            else:
                disc_k += 1

        if k_pairs:
            acc_k: Optional[float] = float(conc_k / float(len(k_pairs)))
            tau_k: Optional[float] = float((conc_k - disc_k) / float(len(k_pairs)))
            if package.active_phases.get(pname, False):
                pair_concordant += conc_k
                pair_discordant += disc_k
                pair_ties_model += tie_k
                pair_total += len(k_pairs)
                if k_proxy_tau is not None:
                    proxy_taus.append(k_proxy_tau)
        else:
            acc_k = None
            tau_k = None

        per_phase_pref[pname] = {
            "active": bool(package.active_phases.get(pname, False)),
            "non_tie_pairs": len(k_pairs),
            "pair_acc": acc_k,
            "kendall_tau": tau_k,
            "proxy_kinematic_tau": k_proxy_tau,
        }

    overall_pref_acc: Optional[float] = (
        float(pair_concordant / float(pair_total)) if pair_total > 0 else None
    )
    overall_tau: Optional[float] = (
        float((pair_concordant - pair_discordant) / float(pair_total))
        if pair_total > 0
        else None
    )
    overall_proxy_tau: Optional[float] = (
        float(np.mean(proxy_taus)) if proxy_taus else None
    )

    # 4. Balanced embodiment-ID linear leakage probe
    leakage = _embodiment_leakage_probe(h_mean, windows, seed=seed)

    # 5. OOD rejection rate on clean windows
    ood_flags = []
    for idx in clean_idx:
        h_last = h_all[idx, -1].cpu().numpy()
        ood_flags.append(package.ood_model.score(h_last, windows[idx].masks[-1])["is_hard_ood"])
    hard_ood_rate = float(np.mean(ood_flags)) if ood_flags else None

    return {
        "split_label": split_label,
        "package_sha256": package.package_sha256,
        "preference_source": preference_source,
        "embodiments_present": sorted(set(w.embodiment_name for w in windows)),
        "clean_window_count": len(clean_idx),
        "retrieval": retrieval,
        "frozen_phase_acc": phase_acc if clean_idx else None,
        "active_non_tie_pair_count": pair_total,
        "preference_pair_acc_active": overall_pref_acc,
        "preference_kendall_tau_active": overall_tau,
        "proxy_kinematic_kendall_tau_active": overall_proxy_tau,
        "per_phase_preference": per_phase_pref,
        "embodiment_leakage_probe": leakage,
        "hard_ood_rate": hard_ood_rate,
    }
