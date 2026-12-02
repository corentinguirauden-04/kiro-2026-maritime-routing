"""Métaheuristique haute vitesse Numba — Cold-Start Multi-Basin ALNS + SA + VND (Round 2).

Exploration 100 % à froid (aucun warm-start depuis ``best_solutions/``) et 100 % autonome
en sandbox (Numba ``@njit`` + SciPy HiGHS, zéro Gurobi/réseau, <= 4 threads CPU) :

1. **Oracle PL HiGHS rapide (~0.13s/bassin) par combinaison radicale ``w[m]``** :
   Résout un PL agrégé spécifique au bassin (compagnies bannies / forcées ON / biaisées)
   pour extraire une carte coordonnée globale de contrats sites ``e_lp[m, t]`` évitant la
   fragmentation des 118 slots dès la construction à froid.
2. **Noyaux Numba ``@njit`` purement linéaires (> 1 M évals/s)** :
   - Masque 2D ``ban_mt[M, T]`` (interdiction au niveau couple compagnie-site) ;
   - Guidage par bassin (``car_u_mult[M]``, ``car_fc_mult[M]``, ``site_bon[M, T]``) ;
   - Pénalité de petits contrats appliquée sur ``n_f`` (jamais sur ``x2``) pour protéger
     les paires ``reg-reg`` à 1 TEU nominal tout en éliminant les contrats parasites ;
   - Réparation Regret-2 fenêtrée en ``@njit`` + multi-splits (``hi``, ``lo``).
3. **ALNS + Recuit Simulé + VND à descente de crête LSE (hors boucle interne)** :
   - Swaps de contrats ciblés ``(m, t_out) -> (m, t_in)`` vers les hubs SPOT ;
   - Purge des contrats parasites ``< 200 TEU`` ;
   - Destructions massives 40 à 60 % des flux + reconstruction Regret-2 / gloutonne ;
   - Poids lagrangiens itératifs (MWU) + redémarrages à froid ;
   - Réutilisation ``y`` Min-Max exacte via SciPy HiGHS (``linprog`` + ``milp`` filtré).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
from typing import Any

# Limite stricte à 4 threads CPU max (cohabitation sur Mac 10 cœurs).
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "4")

from numba import njit
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution


# =============================================================================
# Noyaux Numba @njit haute vitesse (zéro math.exp dans la boucle interne)
# =============================================================================


@njit(cache=True)
def _ceil_div(a: int, b: int) -> int:
    """Division entière plafond pour b > 0."""
    return -((-a) // b)


@njit(cache=True)
def _touch_site_jit(
    s: int, m: int, t_d: int, t_a: int, diff_t: bool, fc: int, sign: int,
    site_refs: np.ndarray, sites_used: np.ndarray, scen_vf: np.ndarray,
) -> None:
    """Met à jour les compteurs de sites actifs et coûts fixes pour (s, m)."""
    if sign > 0:
        if site_refs[s, m, t_d] == 0:
            sites_used[s, m] += 1
            scen_vf[s] += fc
        site_refs[s, m, t_d] += 1
        if diff_t:
            if site_refs[s, m, t_a] == 0:
                sites_used[s, m] += 1
                scen_vf[s] += fc
            site_refs[s, m, t_a] += 1
    else:
        site_refs[s, m, t_d] -= 1
        if site_refs[s, m, t_d] == 0:
            sites_used[s, m] -= 1
            scen_vf[s] -= fc
        if diff_t:
            site_refs[s, m, t_a] -= 1
            if site_refs[s, m, t_a] == 0:
                sites_used[s, m] -= 1
                scen_vf[s] -= fc


@njit(cache=True)
def _apply_flow_jit(
    fid: int, r1: int, x1: int, r2: int, x2: int, sign: int,
    inst_p: tuple, st_p: tuple,
) -> None:
    """Ajoute (sign=+1) ou retire (sign=-1) l'affectation d'un flux en O(S)."""
    if x1 <= 0 and x2 <= 0:
        return
    (flow_n, flow_td, flow_ta, _, _, _, _, r_car, r_pd, r_pa, r_u, _, _,
     c_fc, _, _, _, _, _, dis) = inst_p
    port_load, car_load, site_refs, sites_used, s_in, s_out, scen_vf, _ = st_p

    num_s = scen_vf.shape[0]
    n_f = flow_n[fid]
    t_d, t_a = flow_td[fid], flow_ta[fid]
    diff_t = t_a != t_d
    m1, p1d, p1a, u1 = r_car[r1], r_pd[r1], r_pa[r1], r_u[r1]
    fc1 = c_fc[m1]
    s_out[t_d, m1] += sign * x1
    s_in[t_a, m1] += sign * x1

    if x2 <= 0:
        v = sign * x1
        vu = v * u1
        for s in range(num_s):
            port_load[s, p1d] += v
            port_load[s, p1a] += v
            car_load[s, m1] += v
            scen_vf[s] += vu
            _touch_site_jit(s, m1, t_d, t_a, diff_t, fc1, sign, site_refs, sites_used, scen_vf)
    else:
        m2, p2d, p2a, u2 = r_car[r2], r_pd[r2], r_pa[r2], r_u[r2]
        fc2 = c_fc[m2]
        s_out[t_d, m2] += sign * x2
        s_in[t_a, m2] += sign * x2
        for s in range(num_s):
            d1, d2 = dis[s, r1], dis[s, r2]
            xs1 = 0 if d1 else (n_f if d2 else x1)
            xs2 = 0 if d2 else (n_f if d1 else x2)
            if xs1 > 0:
                v1 = sign * xs1
                port_load[s, p1d] += v1
                port_load[s, p1a] += v1
                car_load[s, m1] += v1
                scen_vf[s] += v1 * u1
                _touch_site_jit(s, m1, t_d, t_a, diff_t, fc1, sign, site_refs, sites_used, scen_vf)
            if xs2 > 0:
                v2 = sign * xs2
                port_load[s, p2d] += v2
                port_load[s, p2a] += v2
                car_load[s, m2] += v2
                scen_vf[s] += v2 * u2
                _touch_site_jit(s, m2, t_d, t_a, diff_t, fc2, sign, site_refs, sites_used, scen_vf)


@njit(cache=True)
def _rebuild_state_jit(
    f_r1: np.ndarray, f_x1: np.ndarray, f_r2: np.ndarray, f_x2: np.ndarray,
    inst_p: tuple, st_p: tuple,
) -> None:
    """Reconstruit les tableaux incrémentaux à partir des vecteurs flux."""
    port_load, car_load, site_refs, sites_used, s_in, s_out, scen_vf, _ = st_p
    port_load[:] = 0
    car_load[:] = 0
    site_refs[:] = 0
    sites_used[:] = 0
    s_in[:] = 0
    s_out[:] = 0
    scen_vf[:] = 0
    for fid in range(f_r1.shape[0]):
        if f_x1[fid] > 0 or f_x2[fid] > 0:
            _apply_flow_jit(fid, f_r1[fid], f_x1[fid], f_r2[fid], f_x2[fid], 1, inst_p, st_p)


@njit(cache=True)
def _check_all_feasible_jit(inst_p: tuple, st_p: tuple) -> bool:
    """Vérifie en O(S*(P+M)) la faisabilité stricte de toutes les capacités."""
    p_man, c_tr, c_min, c_maxs = inst_p[14], inst_p[15], inst_p[16], inst_p[17]
    port_load, car_load, _, sites_used, _, _, _, _ = st_p
    num_s, num_p = port_load.shape[0], port_load.shape[1]
    num_m = car_load.shape[1]
    for s in range(num_s):
        for p in range(num_p):
            if port_load[s, p] > p_man[p]:
                return False
        for m in range(num_m):
            cl = car_load[s, m]
            if cl > c_tr[m] or (cl > 0 and cl < c_min[m]) or sites_used[s, m] > c_maxs[m]:
                return False
    return True


@njit(cache=True)
def _eval_single_strict(
    r1: int, n_f: int, t_d: int, t_a: int, old_m1: int, old_m2: int,
    check_min: bool, inst_p: tuple, st_p: tuple,
) -> bool:
    """Vérifie en O(S) la faisabilité stricte d'une route unique invulnérable."""
    r_car, r_pd, r_pa = inst_p[7], inst_p[8], inst_p[9]
    p_man, c_tr, c_min, c_maxs = inst_p[14], inst_p[15], inst_p[16], inst_p[17]
    port_load, car_load, site_refs, sites_used, _, _, _, _ = st_p

    num_s = port_load.shape[0]
    diff_t = t_a != t_d
    m1, p1d, p1a = r_car[r1], r_pd[r1], r_pa[r1]
    same_p = p1d == p1a
    chk1 = check_min and old_m1 >= 0 and old_m1 != m1
    chk2 = check_min and old_m2 >= 0 and old_m2 != old_m1 and old_m2 != m1

    for s in range(num_s):
        if chk1 and 0 < car_load[s, old_m1] < c_min[old_m1]:
            return False
        if chk2 and 0 < car_load[s, old_m2] < c_min[old_m2]:
            return False
        if same_p:
            if port_load[s, p1d] + 2 * n_f > p_man[p1d]:
                return False
        else:
            if port_load[s, p1d] + n_f > p_man[p1d] or port_load[s, p1a] + n_f > p_man[p1a]:
                return False
        cl1 = car_load[s, m1] + n_f
        if cl1 > c_tr[m1] or (check_min and cl1 < c_min[m1]):
            return False
        ex1 = (1 if site_refs[s, m1, t_d] == 0 else 0) + (
            1 if (diff_t and site_refs[s, m1, t_a] == 0) else 0
        )
        if sites_used[s, m1] + ex1 > c_maxs[m1]:
            return False
    return True


@njit(cache=True)
def _eval_pair_strict_interval(
    r1: int, r2: int, n_f: int, t_d: int, t_a: int, old_m1: int, old_m2: int,
    check_min: bool, inst_p: tuple, st_p: tuple,
) -> tuple[int, int]:
    """Calcule l'intervalle exact [lo, hi] de x1 faisable pour une paire (r1, r2)."""
    r_car, r_pd, r_pa = inst_p[7], inst_p[8], inst_p[9]
    p_man, c_tr, c_min, c_maxs, dis = inst_p[14], inst_p[15], inst_p[16], inst_p[17], inst_p[19]
    port_load, car_load, site_refs, sites_used, _, _, _, _ = st_p

    lo, hi = 1, n_f - 1
    if lo > hi:
        return 1, 0
    num_s = port_load.shape[0]
    diff_t = t_a != t_d
    m1, p1d, p1a = r_car[r1], r_pd[r1], r_pa[r1]
    m2, p2d, p2a = r_car[r2], r_pd[r2], r_pa[r2]
    same_m = m1 == m2

    u_p = np.empty(4, dtype=np.int64)
    u_c1 = np.zeros(4, dtype=np.int64)
    u_c2 = np.zeros(4, dtype=np.int64)
    n_up = 0
    for idx_p in range(4):
        pid = p1d if idx_p == 0 else (p1a if idx_p == 1 else (p2d if idx_p == 2 else p2a))
        is1 = idx_p < 2
        k_f = -1
        for k in range(n_up):
            if u_p[k] == pid:
                k_f = k
                break
        if k_f < 0:
            k_f = n_up
            u_p[n_up] = pid
            n_up += 1
        if is1:
            u_c1[k_f] += 1
        else:
            u_c2[k_f] += 1

    chk1 = check_min and old_m1 >= 0 and old_m1 != m1 and old_m1 != m2
    chk2 = check_min and old_m2 >= 0 and old_m2 != old_m1 and old_m2 != m1 and old_m2 != m2

    for s in range(num_s):
        if chk1 and 0 < car_load[s, old_m1] < c_min[old_m1]:
            return 1, 0
        if chk2 and 0 < car_load[s, old_m2] < c_min[old_m2]:
            return 1, 0
        d1, d2 = dis[s, r1], dis[s, r2]
        if d1:
            if (p2d == p2a and port_load[s, p2d] + 2 * n_f > p_man[p2d]) or (
                p2d != p2a and (port_load[s, p2d] + n_f > p_man[p2d] or port_load[s, p2a] + n_f > p_man[p2a])
            ):
                return 1, 0
            cl2 = car_load[s, m2] + n_f
            if cl2 > c_tr[m2] or (check_min and cl2 < c_min[m2]):
                return 1, 0
            if check_min and not same_m and (old_m1 == m1 or old_m2 == m1):
                if 0 < car_load[s, m1] < c_min[m1]:
                    return 1, 0
            ex2 = (1 if site_refs[s, m2, t_d] == 0 else 0) + (
                1 if (diff_t and site_refs[s, m2, t_a] == 0) else 0
            )
            if sites_used[s, m2] + ex2 > c_maxs[m2]:
                return 1, 0
        elif d2:
            if (p1d == p1a and port_load[s, p1d] + 2 * n_f > p_man[p1d]) or (
                p1d != p1a and (port_load[s, p1d] + n_f > p_man[p1d] or port_load[s, p1a] + n_f > p_man[p1a])
            ):
                return 1, 0
            cl1 = car_load[s, m1] + n_f
            if cl1 > c_tr[m1] or (check_min and cl1 < c_min[m1]):
                return 1, 0
            if check_min and not same_m and (old_m1 == m2 or old_m2 == m2):
                if 0 < car_load[s, m2] < c_min[m2]:
                    return 1, 0
            ex1 = (1 if site_refs[s, m1, t_d] == 0 else 0) + (
                1 if (diff_t and site_refs[s, m1, t_a] == 0) else 0
            )
            if sites_used[s, m1] + ex1 > c_maxs[m1]:
                return 1, 0
        else:
            ex1 = (1 if site_refs[s, m1, t_d] == 0 else 0) + (
                1 if (diff_t and site_refs[s, m1, t_a] == 0) else 0
            )
            if sites_used[s, m1] + ex1 > c_maxs[m1]:
                return 1, 0
            if not same_m:
                ex2 = (1 if site_refs[s, m2, t_d] == 0 else 0) + (
                    1 if (diff_t and site_refs[s, m2, t_a] == 0) else 0
                )
                if sites_used[s, m2] + ex2 > c_maxs[m2]:
                    return 1, 0
            for k in range(n_up):
                pid, c1, c2 = u_p[k], u_c1[k], u_c2[k]
                slack = p_man[pid] - port_load[s, pid] - c2 * n_f
                diff = c1 - c2
                if diff == 0:
                    if slack < 0:
                        return 1, 0
                elif diff > 0:
                    ub = slack // diff
                    if ub < hi:
                        hi = ub
                else:
                    lb = _ceil_div(-slack, -diff)
                    if lb > lo:
                        lo = lb
                if lo > hi:
                    return 1, 0
            if same_m:
                cl = car_load[s, m1] + n_f
                if cl > c_tr[m1] or (check_min and cl < c_min[m1]):
                    return 1, 0
            else:
                b1, b2 = car_load[s, m1], car_load[s, m2]
                hi = min(hi, c_tr[m1] - b1)
                lo = max(lo, n_f - (c_tr[m2] - b2))
                if check_min:
                    lo = max(lo, c_min[m1] - b1)
                    hi = min(hi, n_f - (c_min[m2] - b2))
                if lo > hi:
                    return 1, 0
    return lo, hi


@njit(cache=True)
def _route_reuse_credit(
    r: int, xv: int, t_d: int, t_a: int, bonus: float, inst_p: tuple, st_p: tuple,
) -> int:
    """Estime en O(1) le gain marginal de réutilisation d'une route sur (t_d, t_a)."""
    if bonus <= 0.0 or xv <= 0:
        return 0
    r_car, r_tdc, r_tac, s_reut = inst_p[7], inst_p[11], inst_p[12], inst_p[18]
    s_in, s_out = st_p[4], st_p[5]
    m = r_car[r]
    cred = 0
    rta = s_reut[t_a]
    if rta > 0:
        avail = min(s_out[t_a, m], rta) - s_in[t_a, m]
        if avail > 0:
            cred += int(bonus * float(min(xv, avail) * r_tac[r]))
    rtd = s_reut[t_d]
    if rtd > 0:
        avail = min(s_in[t_d, m], rtd) - s_out[t_d, m]
        if avail > 0:
            cred += int(bonus * float(min(xv, avail) * r_tdc[r]))
    return cred


@njit(cache=True)
def _score_guided_jit(
    r1: int, x1: int, r2: int, x2: int, n_f: int, t_d: int, t_a: int,
    inst_p: tuple, st_p: tuple, guide_p: tuple, scen_weights: np.ndarray,
) -> tuple[int, int, float]:
    """Calcule (max_total, sum_total, weighted_total) en O(S) purement linéaire."""
    r_car, r_u, c_fc, dis = inst_p[7], inst_p[10], inst_p[13], inst_p[19]
    site_refs, scen_vf, scen_reuse = st_p[2], st_p[6], st_p[7]
    (_, car_u_mult, car_fc_mult, site_bon, fixed_mult, reuse_bonus,
     small_thresh, small_pen) = guide_p

    num_s = scen_vf.shape[0]
    diff_t = t_a != t_d
    small_factor = 0.0
    if small_pen > 0.0 and n_f < small_thresh:
        small_factor = small_pen * (float(small_thresh - n_f) / float(small_thresh))

    m1 = r_car[r1]
    u1 = int(float(r_u[r1]) * car_u_mult[m1])
    fc1 = int(float(c_fc[m1]) * (fixed_mult * car_fc_mult[m1] + small_factor))
    sbon1 = int(site_bon[m1, t_d] + (site_bon[m1, t_a] if diff_t else 0.0))
    cred1 = _route_reuse_credit(r1, x1, t_d, t_a, reuse_bonus, inst_p, st_p)

    max_c, sum_c, w_c = -1, 0, 0.0
    if x2 <= 0:
        v_add = u1 * x1 - cred1 + sbon1
        for s in range(num_s):
            ex1 = (1 if site_refs[s, m1, t_d] == 0 else 0) + (
                1 if (diff_t and site_refs[s, m1, t_a] == 0) else 0
            )
            c = scen_vf[s] + v_add + ex1 * fc1 - scen_reuse[s]
            if c > max_c:
                max_c = c
            sum_c += c
            w_c += scen_weights[s] * float(c)
    else:
        m2 = r_car[r2]
        u2 = int(float(r_u[r2]) * car_u_mult[m2])
        fc2 = int(float(c_fc[m2]) * (fixed_mult * car_fc_mult[m2] + small_factor))
        same_m = m1 == m2
        sbon2 = 0 if same_m else int(site_bon[m2, t_d] + (site_bon[m2, t_a] if diff_t else 0.0))
        cred2 = _route_reuse_credit(r2, x2, t_d, t_a, reuse_bonus, inst_p, st_p)
        v_both = u1 * x1 + u2 * x2 - cred1 - cred2 + sbon1 + sbon2
        v_1 = u1 * n_f - cred1 + sbon1
        v_2 = u2 * n_f - cred2 + (sbon1 if same_m else sbon2)
        for s in range(num_s):
            d1, d2 = dis[s, r1], dis[s, r2]
            if d1:
                ex2 = (1 if site_refs[s, m2, t_d] == 0 else 0) + (
                    1 if (diff_t and site_refs[s, m2, t_a] == 0) else 0
                )
                c = scen_vf[s] + v_2 + ex2 * fc2 - scen_reuse[s]
            elif d2:
                ex1 = (1 if site_refs[s, m1, t_d] == 0 else 0) + (
                    1 if (diff_t and site_refs[s, m1, t_a] == 0) else 0
                )
                c = scen_vf[s] + v_1 + ex1 * fc1 - scen_reuse[s]
            else:
                ex1 = (1 if site_refs[s, m1, t_d] == 0 else 0) + (
                    1 if (diff_t and site_refs[s, m1, t_a] == 0) else 0
                )
                if same_m:
                    fix_add = ex1 * fc1
                else:
                    ex2 = (1 if site_refs[s, m2, t_d] == 0 else 0) + (
                        1 if (diff_t and site_refs[s, m2, t_a] == 0) else 0
                    )
                    fix_add = ex1 * fc1 + ex2 * fc2
                c = scen_vf[s] + v_both + fix_add - scen_reuse[s]
            if c > max_c:
                max_c = c
            sum_c += c
            w_c += scen_weights[s] * float(c)
    return max_c, sum_c, w_c


@njit(cache=True)
def _find_best_option_jit(
    fid: int, old_m1: int, old_m2: int, check_min: bool, w_alpha: float,
    try_multi_split: bool, noise_scale: float, rng_state: np.ndarray,
    inst_p: tuple, st_p: tuple, guide_p: tuple, scen_weights: np.ndarray,
) -> tuple[bool, int, int, int, int, int, int, float, float]:
    """Trouve la meilleure option pour ``fid`` (et 2e score pour Regret-2)."""
    flow_n, flow_td, flow_ta = inst_p[0], inst_p[1], inst_p[2]
    opt_off, opt_r1, opt_r2, r_car = inst_p[4], inst_p[5], inst_p[6], inst_p[7]
    ban_mt, car_u_mult = guide_p[0], guide_p[1]
    n_f, t_d, t_a = flow_n[fid], flow_td[fid], flow_ta[fid]
    use_w = w_alpha > 0.0

    found = False
    br1, bx1, br2, bx2 = -1, 0, -1, 0
    bmax = 9_000_000_000_000_000_000
    bsum = 9_000_000_000_000_000_000
    bkey, skey = 1e30, 1e30
    seed_v = rng_state[0]

    for idx in range(opt_off[fid], opt_off[fid + 1]):
        r1, r2 = opt_r1[idx], opt_r2[idx]
        m1 = r_car[r1]
        if ban_mt[m1, t_d] or ban_mt[m1, t_a]:
            continue
        if r2 < 0:
            if not _eval_single_strict(r1, n_f, t_d, t_a, old_m1, old_m2, check_min, inst_p, st_p):
                continue
            mc, sc, wc = _score_guided_jit(
                r1, n_f, r1, 0, n_f, t_d, t_a, inst_p, st_p, guide_p, scen_weights
            )
            key = ((1.0 - w_alpha) * float(mc) + w_alpha * wc) if use_w else float(mc)
            if noise_scale > 0.0:
                seed_v = (seed_v * 6364136223846793005 + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
                key *= 1.0 + noise_scale * (float(seed_v & 0xFFFFFF) / 16777216.0 - 0.5)
            better = (
                (not found)
                or ((use_w or noise_scale > 0.0) and key < bkey)
                or ((not use_w and noise_scale <= 0.0) and (mc < bmax or (mc == bmax and sc < bsum)))
            )
            if better:
                if found and bkey < skey:
                    skey = bkey
                found = True
                br1, bx1, br2, bx2, bmax, bsum, bkey = r1, n_f, r1, 0, mc, sc, key
            elif key < skey:
                skey = key
        else:
            m2 = r_car[r2]
            if ban_mt[m2, t_d] or ban_mt[m2, t_a]:
                continue
            lo, hi = _eval_pair_strict_interval(
                r1, r2, n_f, t_d, t_a, old_m1, old_m2, check_min, inst_p, st_p
            )
            if lo > hi:
                continue
            n_sp = 2 if (lo < hi and (try_multi_split or car_u_mult[m2] < car_u_mult[m1] - 1e-6)) else 1
            best_opt_key = 1e30
            for k_sp in range(n_sp):
                x1c = hi if k_sp == 0 else lo
                x2c = n_f - x1c
                mc, sc, wc = _score_guided_jit(
                    r1, x1c, r2, x2c, n_f, t_d, t_a, inst_p, st_p, guide_p, scen_weights
                )
                key = ((1.0 - w_alpha) * float(mc) + w_alpha * wc) if use_w else float(mc)
                if noise_scale > 0.0:
                    seed_v = (seed_v * 6364136223846793005 + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
                    key *= 1.0 + noise_scale * (float(seed_v & 0xFFFFFF) / 16777216.0 - 0.5)
                if key < best_opt_key:
                    best_opt_key = key
                better = (
                    (not found)
                    or ((use_w or noise_scale > 0.0) and key < bkey)
                    or ((not use_w and noise_scale <= 0.0) and (mc < bmax or (mc == bmax and sc < bsum)))
                )
                if better:
                    if found and bkey < skey:
                        skey = bkey
                    found = True
                    br1, bx1, br2, bx2, bmax, bsum, bkey = r1, x1c, r2, x2c, mc, sc, key
                elif key < skey and k_sp == 0:
                    skey = key
            if best_opt_key > bkey and best_opt_key < skey:
                skey = best_opt_key

    rng_state[0] = seed_v
    return found, br1, bx1, br2, bx2, bmax, bsum, bkey, skey


@njit(cache=True)
def _find_best_boost_jit(
    fid: int, target_m: int, still_bad: np.ndarray, min_req: int,
    inst_p: tuple, st_p: tuple, guide_p: tuple, scen_weights: np.ndarray,
) -> tuple[bool, int, int, int, int]:
    """Trouve en Numba la meilleure option sur ``target_m`` réduisant son déficit."""
    flow_n, flow_td, flow_ta = inst_p[0], inst_p[1], inst_p[2]
    opt_off, opt_r1, opt_r2, r_car, dis = inst_p[4], inst_p[5], inst_p[6], inst_p[7], inst_p[19]
    car_load, ban_mt = st_p[1], guide_p[0]
    n_f, t_d, t_a = flow_n[fid], flow_td[fid], flow_ta[fid]
    n_bad = still_bad.shape[0]
    found, best_red, best_mc = False, 0, 9_000_000_000_000_000_000
    br1, bx1, br2, bx2 = -1, 0, -1, 0

    for idx in range(opt_off[fid], opt_off[fid + 1]):
        r1, r2 = opt_r1[idx], opt_r2[idx]
        m1 = r_car[r1]
        m2 = r_car[r2] if r2 >= 0 else -1
        if (m1 != target_m and m2 != target_m) or ban_mt[m1, t_d] or ban_mt[m1, t_a]:
            continue
        if r2 >= 0 and (ban_mt[m2, t_d] or ban_mt[m2, t_a]):
            continue
        if r2 < 0:
            if not _eval_single_strict(r1, n_f, t_d, t_a, -1, -1, False, inst_p, st_p):
                continue
            x1c, x2c, r2c, red = n_f, 0, r1, 0
            for i in range(n_bad):
                df = min_req - car_load[still_bad[i], target_m]
                if df > 0:
                    red += n_f if n_f < df else df
        else:
            lo, hi = _eval_pair_strict_interval(r1, r2, n_f, t_d, t_a, -1, -1, False, inst_p, st_p)
            if lo > hi:
                continue
            x1c = hi if m1 == target_m else lo
            x2c, r2c, red = n_f - x1c, r2, 0
            for i in range(n_bad):
                sc = still_bad[i]
                df = min_req - car_load[sc, target_m]
                if df <= 0:
                    continue
                d1, d2 = dis[sc, r1], dis[sc, r2]
                add_m = (0 if (m1 != target_m or d1) else (n_f if d2 else x1c)) + (
                    0 if (m2 != target_m or d2) else (n_f if d1 else x2c)
                )
                if add_m > 0:
                    red += add_m if add_m < df else df
        if red <= 0:
            continue
        mc, _, _ = _score_guided_jit(
            r1, x1c, r2c, x2c, n_f, t_d, t_a, inst_p, st_p, guide_p, scen_weights
        )
        if (not found) or red > best_red or (red == best_red and mc < best_mc):
            found, best_red, best_mc = True, red, mc
            br1, bx1, br2, bx2 = r1, x1c, r2c, x2c
    return found, br1, bx1, br2, bx2


@njit(cache=True)
def _repair_greedy_jit(
    destroyed: np.ndarray, f_r1: np.ndarray, f_x1: np.ndarray,
    f_r2: np.ndarray, f_x2: np.ndarray, check_min: bool, w_alpha: float,
    try_multi_split: bool, noise_scale: float, rng_state: np.ndarray,
    inst_p: tuple, st_p: tuple, guide_p: tuple, scen_weights: np.ndarray,
) -> int:
    """Réinsertion gloutonne ultra-rapide en Numba."""
    flow_n, flow_spot, opt_off = inst_p[0], inst_p[3], inst_p[4]
    q, evals = destroyed.shape[0], 0
    for i in range(q):
        fid = destroyed[i]
        n_f = flow_n[fid]
        if n_f <= 0:
            continue
        evals += opt_off[fid + 1] - opt_off[fid]
        found, br1, bx1, br2, bx2, _, _, _, _ = _find_best_option_jit(
            fid, -1, -1, check_min, w_alpha, try_multi_split, noise_scale,
            rng_state, inst_p, st_p, guide_p, scen_weights,
        )
        if not found:
            r_sp = flow_spot[fid]
            br1, bx1, br2, bx2 = r_sp, n_f, r_sp, 0
        f_r1[fid], f_x1[fid], f_r2[fid], f_x2[fid] = br1, bx1, br2, bx2
        _apply_flow_jit(fid, br1, bx1, br2, bx2, 1, inst_p, st_p)
    return evals


@njit(cache=True)
def _repair_regret_window_jit(
    destroyed: np.ndarray, window: int, f_r1: np.ndarray, f_x1: np.ndarray,
    f_r2: np.ndarray, f_x2: np.ndarray, check_min: bool, w_alpha: float,
    noise_scale: float, rng_state: np.ndarray, inst_p: tuple, st_p: tuple,
    guide_p: tuple, scen_weights: np.ndarray,
) -> int:
    """Réinsertion Regret-2 fenêtrée haute vitesse (40-60 % de destruction en qq ms)."""
    flow_n, flow_spot, opt_off = inst_p[0], inst_p[3], inst_p[4]
    q = destroyed.shape[0]
    done = np.zeros(q, dtype=np.bool_)
    evals = 0
    for _ in range(q):
        pick_i, pick_reg = -1, -1.0
        pr1, px1, pr2, px2 = -1, 0, -1, 0
        scanned = 0
        for i in range(q):
            if done[i]:
                continue
            fid = destroyed[i]
            n_f = flow_n[fid]
            if n_f <= 0:
                done[i] = True
                continue
            evals += opt_off[fid + 1] - opt_off[fid]
            found, br1, bx1, br2, bx2, _, _, k1, k2 = _find_best_option_jit(
                fid, -1, -1, check_min, w_alpha, False, noise_scale,
                rng_state, inst_p, st_p, guide_p, scen_weights,
            )
            if not found:
                r_sp = flow_spot[fid]
                br1, bx1, br2, bx2, reg = r_sp, n_f, r_sp, 0, 1e18
            else:
                reg = (k2 - k1) if k2 < 1e29 else 1e18
            if pick_i < 0 or reg > pick_reg:
                pick_i, pick_reg, pr1, px1, pr2, px2 = i, reg, br1, bx1, br2, bx2
            scanned += 1
            if scanned >= window:
                break
        if pick_i < 0:
            break
        done[pick_i] = True
        fid = destroyed[pick_i]
        f_r1[fid], f_x1[fid], f_r2[fid], f_x2[fid] = pr1, px1, pr2, px2
        _apply_flow_jit(fid, pr1, px1, pr2, px2, 1, inst_p, st_p)
    return evals


@njit(cache=True)
def _vnd_relocate_pass_jit(
    flow_order: np.ndarray, f_r1: np.ndarray, f_x1: np.ndarray,
    f_r2: np.ndarray, f_x2: np.ndarray, check_min: bool, w_alpha: float,
    try_multi_split: bool, inst_p: tuple, st_p: tuple, guide_p: tuple,
    scen_weights: np.ndarray,
) -> tuple[int, int]:
    """Passe VND (N1+N2) : relocalise et optimise le split exact de chaque flux."""
    flow_n, flow_td, flow_ta, opt_off, r_car = inst_p[0], inst_p[1], inst_p[2], inst_p[4], inst_p[7]
    scen_vf, scen_reuse = st_p[6], st_p[7]
    reuse_bonus = guide_p[5]
    use_w = w_alpha > 0.0
    moves, evals = 0, 0
    rng_d = np.array([1234567], dtype=np.int64)

    for idx_f in range(flow_order.shape[0]):
        fid = flow_order[idx_f]
        if flow_n[fid] <= 0:
            continue
        cr1, cx1, cr2, cx2 = f_r1[fid], f_x1[fid], f_r2[fid], f_x2[fid]
        om1 = r_car[cr1] if cx1 > 0 else -1
        om2 = r_car[cr2] if cx2 > 0 else -1

        cur_max, cur_sum, cur_w = -1, 0, 0.0
        for s in range(scen_vf.shape[0]):
            c = scen_vf[s] - scen_reuse[s]
            if c > cur_max:
                cur_max = c
            cur_sum += c
            cur_w += scen_weights[s] * float(c)
        cur_key = (1.0 - w_alpha) * float(cur_max) + w_alpha * cur_w

        _apply_flow_jit(fid, cr1, cx1, cr2, cx2, -1, inst_p, st_p)
        if reuse_bonus > 0.0:
            cm_b, cs_b, cw_b = _score_guided_jit(
                cr1, cx1, cr2, cx2, flow_n[fid], flow_td[fid], flow_ta[fid],
                inst_p, st_p, guide_p, scen_weights,
            )
            cur_max, cur_sum = cm_b, cs_b
            cur_key = (1.0 - w_alpha) * float(cm_b) + w_alpha * cw_b

        evals += opt_off[fid + 1] - opt_off[fid]
        found, br1, bx1, br2, bx2, bmax, bsum, bkey, _ = _find_best_option_jit(
            fid, om1, om2, check_min, w_alpha, try_multi_split, 0.0,
            rng_d, inst_p, st_p, guide_p, scen_weights,
        )
        changed = found and (br1 != cr1 or bx1 != cx1 or br2 != cr2 or bx2 != cx2)
        accept = changed and (
            (bkey < cur_key - 1.0 and bmax <= cur_max + 220_000)
            if use_w
            else (bmax < cur_max or (bmax == cur_max and bsum < cur_sum))
        )
        if accept:
            f_r1[fid], f_x1[fid], f_r2[fid], f_x2[fid] = br1, bx1, br2, bx2
            _apply_flow_jit(fid, br1, bx1, br2, bx2, 1, inst_p, st_p)
            moves += 1
        else:
            _apply_flow_jit(fid, cr1, cx1, cr2, cx2, 1, inst_p, st_p)
    return moves, evals


@njit(cache=True)
def _compute_weighted_reuse_jit(
    f_r1: np.ndarray, f_x1: np.ndarray, f_r2: np.ndarray, f_x2: np.ndarray,
    scen_vf: np.ndarray, r_car: np.ndarray, r_td: np.ndarray, r_ta: np.ndarray,
    r_tdc: np.ndarray, r_tac: np.ndarray, s_reut: np.ndarray,
    reut_sites: np.ndarray, dis: np.ndarray, num_r: int, num_m: int, num_rounds: int,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Optimise la réutilisation ``y`` orientée pire-cas par poids multiplicatifs."""
    num_s, num_f = scen_vf.shape[0], f_r1.shape[0]
    x_nom = np.zeros(num_r, dtype=np.int64)
    act_r = np.empty(2 * num_f, dtype=np.int64)
    n_act = 0
    for f in range(num_f):
        for r, x in ((f_r1[f], f_x1[f]), (f_r2[f], f_x2[f])):
            if x > 0:
                if x_nom[r] == 0:
                    act_r[n_act] = r
                    n_act += 1
                x_nom[r] += x

    n_rs = reut_sites.shape[0]
    site_to_rs = np.full(s_reut.shape[0], -1, dtype=np.int64)
    for k in range(n_rs):
        site_to_rs[reut_sites[k]] = k

    arr_cnt = np.zeros((n_rs, num_m), dtype=np.int64)
    dep_cnt = np.zeros((n_rs, num_m), dtype=np.int64)
    for i in range(n_act):
        r = act_r[i]
        m = r_car[r]
        ka, kd = site_to_rs[r_ta[r]], site_to_rs[r_td[r]]
        if ka >= 0:
            arr_cnt[ka, m] += 1
        if kd >= 0:
            dep_cnt[kd, m] += 1

    total_p = int(np.sum(arr_cnt * dep_cnt))
    if total_p == 0:
        empty = np.empty(0, dtype=np.int64)
        return int(scen_vf.max()), np.zeros(num_s, dtype=np.int64), empty, empty, empty

    arr_off = np.zeros(n_rs * num_m + 1, dtype=np.int64)
    dep_off = np.zeros(n_rs * num_m + 1, dtype=np.int64)
    for k in range(n_rs):
        for m in range(num_m):
            idx = k * num_m + m
            arr_off[idx + 1] = arr_off[idx] + arr_cnt[k, m]
            dep_off[idx + 1] = dep_off[idx] + dep_cnt[k, m]

    arr_l = np.empty(arr_off[-1], dtype=np.int64)
    dep_l = np.empty(dep_off[-1], dtype=np.int64)
    a_pos, d_pos = arr_off[:-1].copy(), dep_off[:-1].copy()
    for i in range(n_act):
        r = act_r[i]
        m = r_car[r]
        ka, kd = site_to_rs[r_ta[r]], site_to_rs[r_td[r]]
        if ka >= 0:
            idx = ka * num_m + m
            arr_l[a_pos[idx]] = r
            a_pos[idx] += 1
        if kd >= 0:
            idx = kd * num_m + m
            dep_l[d_pos[idx]] = r
            d_pos[idx] += 1

    p_off = np.zeros(n_rs + 1, dtype=np.int64)
    p_r1 = np.empty(total_p, dtype=np.int64)
    p_r2 = np.empty(total_p, dtype=np.int64)
    p_sv = np.empty(total_p, dtype=np.int64)
    p_al = np.zeros((total_p, num_s), dtype=np.bool_)
    cur = 0
    for k in range(n_rs):
        p_off[k] = cur
        for m in range(num_m):
            idx = k * num_m + m
            for ia in range(arr_off[idx], arr_off[idx + 1]):
                r1 = arr_l[ia]
                sa = r_tac[r1]
                for idp in range(dep_off[idx], dep_off[idx + 1]):
                    r2 = dep_l[idp]
                    sv = sa + r_tdc[r2]
                    if sv <= 0:
                        continue
                    p_r1[cur], p_r2[cur], p_sv[cur] = r1, r2, sv
                    for s in range(num_s):
                        if (not dis[s, r1]) and (not dis[s, r2]):
                            p_al[cur, s] = True
                    cur += 1
    p_off[n_rs] = cur
    n_p = cur
    if n_p == 0:
        empty = np.empty(0, dtype=np.int64)
        return int(scen_vf.max()), np.zeros(num_s, dtype=np.int64), empty, empty, empty

    max_vf = int(scen_vf.max())
    scale = max(float(max_vf) * 0.015, 1.0)
    weights = np.empty(num_s, dtype=np.float64)
    for s in range(num_s):
        weights[s] = math.exp(max(-40.0, float(scen_vf[s] - max_vf) / scale)) + 1e-4
    weights /= weights.sum()

    best_w, best_s = 9_000_000_000_000_000_000, 9_000_000_000_000_000_000
    best_r = np.zeros(num_s, dtype=np.int64)
    best_y = np.zeros(n_p, dtype=np.int64)
    cur_y = np.zeros(n_p, dtype=np.int64)
    cur_r = np.zeros(num_s, dtype=np.int64)
    rem_o = np.empty(num_r, dtype=np.int64)
    rem_i = np.empty(num_r, dtype=np.int64)
    scores = np.empty(n_p, dtype=np.float64)

    for rnd in range(num_rounds):
        for i in range(n_act):
            r = act_r[i]
            rem_o[r] = x_nom[r]
            rem_i[r] = x_nom[r]
        cur_r[:] = 0
        for k in range(n_rs):
            p0, p1 = p_off[k], p_off[k + 1]
            if p0 >= p1:
                continue
            for p in range(p0, p1):
                cur_y[p] = 0
                ws = 0.0
                for s in range(num_s):
                    if p_al[p, s]:
                        ws += weights[s]
                scores[p] = float(p_sv[p]) * ws
            order = np.argsort(-scores[p0:p1])
            rem_t = s_reut[reut_sites[k]]
            for oi in range(order.shape[0]):
                if rem_t <= 0:
                    break
                p = p0 + order[oi]
                if scores[p] <= 0.0:
                    break
                r1, r2 = p_r1[p], p_r2[p]
                take = min(rem_t, min(rem_o[r1], rem_i[r2]))
                if take > 0:
                    cur_y[p] = take
                    rem_o[r1] -= take
                    rem_i[r2] -= take
                    rem_t -= take
                    sv = p_sv[p] * take
                    for s in range(num_s):
                        if p_al[p, s]:
                            cur_r[s] += sv
        w_max, w_tot = -1, 0
        for s in range(num_s):
            ts = scen_vf[s] - cur_r[s]
            if ts > w_max:
                w_max = ts
            w_tot += ts
        if w_max < best_w or (w_max == best_w and w_tot < best_s):
            best_w, best_s = w_max, w_tot
            best_r[:] = cur_r
            best_y[:] = cur_y
        if rnd + 1 < num_rounds:
            sc_r = max(float(w_max) * 0.006, 1.0)
            for s in range(num_s):
                boost = math.exp(max(-30.0, float(scen_vf[s] - cur_r[s] - w_max) / sc_r))
                weights[s] = 0.55 * weights[s] + 0.45 * boost + 1e-5
            weights /= weights.sum()

    nz = int(np.sum(best_y > 0))
    out_r1 = np.empty(nz, dtype=np.int64)
    out_r2 = np.empty(nz, dtype=np.int64)
    out_v = np.empty(nz, dtype=np.int64)
    pos = 0
    for p in range(n_p):
        if best_y[p] > 0:
            out_r1[pos], out_r2[pos], out_v[pos] = p_r1[p], p_r2[p], best_y[p]
            pos += 1
    return best_w, best_r, out_r1, out_r2, out_v


# =============================================================================
# Oracles HiGHS (100 % sandbox) : Réutilisation y exacte + Carte sites LP e[m,t]
# =============================================================================


def solve_exact_minmax_reuse_highs(
    instance: Instance, f_r1: np.ndarray, f_x1: np.ndarray,
    f_r2: np.ndarray, f_x2: np.ndarray, scen_vf: np.ndarray,
    milp_time_limit: float = 0.0,
) -> tuple[int, np.ndarray, dict[tuple[int, int], int]]:
    """Résout ``min_y max_s (scen_vf[s] - save_s(y))`` via HiGHS LP (+ MILP filtré)."""
    num_s, num_r = instance.num_scenarios, instance.num_routes
    x_nom = np.zeros(num_r, dtype=np.int64)
    for f in range(instance.num_flows):
        if f_x1[f] > 0:
            x_nom[int(f_r1[f])] += int(f_x1[f])
        if f_x2[f] > 0:
            x_nom[int(f_r2[f])] += int(f_x2[f])

    reutil = instance.site_reutil
    arr_tm: dict[tuple[int, int], list[int]] = {}
    dep_tm: dict[tuple[int, int], list[int]] = {}
    for r in np.flatnonzero(x_nom > 0):
        ri = int(r)
        m, ta, td = int(instance.route_carrier[ri]), int(instance.route_t_arr[ri]), int(instance.route_t_dep[ri])
        if reutil[ta] > 0:
            arr_tm.setdefault((ta, m), []).append(ri)
        if reutil[td] > 0:
            dep_tm.setdefault((td, m), []).append(ri)

    pairs = [
        (r1, r2, t, int(instance.route_truck_arr_cost[r1]) + int(instance.route_truck_dep_cost[r2]))
        for (t, m), arrs in arr_tm.items()
        for r1 in arrs
        for r2 in dep_tm.get((t, m), ())
        if int(instance.route_truck_arr_cost[r1]) + int(instance.route_truck_dep_cost[r2]) > 0
    ]
    if not pairs:
        return int(scen_vf.max()), np.zeros(num_s, dtype=np.int64), {}

    n_e = len(pairs)
    e_r1 = np.array([p[0] for p in pairs], dtype=np.int64)
    e_r2 = np.array([p[1] for p in pairs], dtype=np.int64)
    e_site = np.array([p[2] for p in pairs], dtype=np.int64)
    e_save_i = np.array([p[3] for p in pairs], dtype=np.int64)
    e_save = e_save_i.astype(np.float64)
    alive = (~instance.scenario_disabled[:, e_r1]) & (~instance.scenario_disabled[:, e_r2])

    u_r1, inv_r1 = np.unique(e_r1, return_inverse=True)
    u_r2, inv_r2 = np.unique(e_r2, return_inverse=True)
    u_t, inv_t = np.unique(e_site, return_inverse=True)
    n_rows = num_s + len(u_r1) + len(u_r2) + len(u_t)

    sc_idx, e_idx = np.nonzero(alive)
    off1, off2, off3 = num_s, num_s + len(u_r1), num_s + len(u_r1) + len(u_r2)
    e_arange = np.arange(n_e, dtype=np.int64)
    rows = np.concatenate([sc_idx, np.arange(num_s), off1 + inv_r1, off2 + inv_r2, off3 + inv_t])
    cols = np.concatenate([e_idx, np.full(num_s, n_e), e_arange, e_arange, e_arange])
    vals = np.concatenate([-e_save[e_idx], np.full(num_s, -1.0), np.ones(3 * n_e)])
    ub = np.concatenate([-scen_vf.astype(np.float64), x_nom[u_r1], x_nom[u_r2], reutil[u_t]])
    a_mat = csc_matrix((vals, (rows, cols)), shape=(n_rows, n_e + 1))

    avg_save = alive.mean(axis=0) * e_save
    eps = 0.05 / max(float(np.sum(avg_save * np.minimum(x_nom[e_r1], x_nom[e_r2]))), 1.0)
    c_obj = np.append(-eps * avg_save, 1.0)
    y_ub = np.minimum(np.minimum(x_nom[e_r1], x_nom[e_r2]), reutil[e_site]).astype(np.float64)
    var_lb, var_ub = np.zeros(n_e + 1, dtype=np.float64), np.append(y_ub, float(scen_vf.max()))

    res_lp = linprog(c_obj, A_ub=a_mat, b_ub=ub, bounds=list(zip(var_lb.tolist(), var_ub.tolist())), method="highs")
    if not res_lp.success or res_lp.x is None:
        return int(scen_vf.max()), np.zeros(num_s, dtype=np.int64), {}

    y_lp = res_lp.x[:n_e]
    z_lb = int(math.ceil(float(res_lp.x[n_e]) - 1e-6))
    y_int = np.maximum(np.floor(y_lp + 1e-7).astype(np.int64), 0)

    def _eval_y(yv: np.ndarray) -> tuple[int, np.ndarray]:
        rv = (alive.astype(np.int64) @ (yv * e_save_i)).astype(np.int64)
        return int((scen_vf - rv).max()), rv

    rem_o, rem_i, rem_t = x_nom.copy(), x_nom.copy(), reutil.copy()
    np.subtract.at(rem_o, e_r1, y_int)
    np.subtract.at(rem_i, e_r2, y_int)
    np.subtract.at(rem_t, e_site, y_int)
    worst_int, reuse_int = _eval_y(y_int)

    if worst_int > z_lb:
        frac = np.flatnonzero((y_lp - y_int) > 1e-4)
        for _ in range(160):
            s_star = int(np.argmax(scen_vf - reuse_int))
            best_e, best_g = -1, 0
            for pool in (frac, np.flatnonzero(alive[s_star])):
                for e in pool:
                    ei = int(e)
                    if (
                        alive[s_star, ei]
                        and e_save_i[ei] > best_g
                        and rem_o[e_r1[ei]] > 0
                        and rem_i[e_r2[ei]] > 0
                        and rem_t[e_site[ei]] > 0
                    ):
                        best_e, best_g = ei, int(e_save_i[ei])
                if best_e >= 0:
                    break
            if best_e < 0:
                break
            cap = int(min(rem_o[e_r1[best_e]], rem_i[e_r2[best_e]], rem_t[e_site[best_e]]))
            gap_s = max(1, worst_int - z_lb)
            step = min(cap, max(1, gap_s // max(2 * best_g, 1)))
            y_int[best_e] += step
            rem_o[e_r1[best_e]] -= step
            rem_i[e_r2[best_e]] -= step
            rem_t[e_site[best_e]] -= step
            reuse_int += alive[:, best_e].astype(np.int64) * (best_g * step)
            worst_int = int((scen_vf - reuse_int).max())
            if worst_int <= z_lb:
                break

    if milp_time_limit >= 0.05 and worst_int > z_lb + 100:
        integ = np.ones(n_e + 1, dtype=np.int8)
        integ[n_e] = 0
        gap_init = worst_int - z_lb
        tot_cur = scen_vf - reuse_int
        thresh = z_lb - max(250_000, 4 * gap_init)
        crit_set = set(int(s) for s in np.flatnonzero(tot_cur >= thresh))
        crit_set.update(int(s) for s in np.argsort(tot_cur)[-min(6, num_s) :])
        cap_rows = np.arange(num_s, n_rows, dtype=np.int64)
        mip_dl = time.perf_counter() + milp_time_limit

        for _ in range(3):
            rem_tl = mip_dl - time.perf_counter()
            if rem_tl < 0.03 or worst_int <= z_lb:
                break
            crit_arr = np.array(sorted(crit_set), dtype=np.int64)
            row_keep = np.concatenate([crit_arr, cap_rows])
            res_mip = milp(
                c=c_obj, integrality=integ, bounds=Bounds(var_lb, var_ub),
                constraints=LinearConstraint(a_mat[row_keep], -np.inf, ub[row_keep]),
                options={"time_limit": rem_tl, "mip_rel_gap": 1e-6},
            )
            if res_mip.x is None:
                break
            y_mip = np.maximum(np.rint(res_mip.x[:n_e]).astype(np.int64), 0)
            if not (
                np.all(np.bincount(e_r1, weights=y_mip, minlength=num_r) <= x_nom)
                and np.all(np.bincount(e_r2, weights=y_mip, minlength=num_r) <= x_nom)
                and np.all(np.bincount(e_site, weights=y_mip, minlength=instance.num_sites) <= reutil)
            ):
                break
            w_m, r_m = _eval_y(y_mip)
            if w_m < worst_int:
                y_int, worst_int, reuse_int = y_mip, w_m, r_m
            s_new = int(np.argmax(scen_vf - r_m))
            if s_new in crit_set:
                break
            crit_set.add(s_new)
            crit_set.update(int(s) for s in np.flatnonzero((scen_vf - r_m) >= w_m - 100_000))

    y_map = {(int(e_r1[e]), int(e_r2[e])): int(y_int[e]) for e in np.flatnonzero(y_int > 0)}
    return worst_int, reuse_int, y_map


def _solve_basin_lp_site_guide(
    inst: Instance,
    banned: tuple[int, ...],
    forced_on: tuple[int, ...],
    u_bias: dict[int, float],
    fail_pen: float = 0.40,
    cap_frac: float = 0.88,
    max_single_car_flow: float = 1.0,
) -> np.ndarray:
    """Résout un PL agrégé HiGHS (~0.12s) renvoyant la carte coordonnée ``e_lp[M, T] in [0, 1]``."""
    R, M, T, F, P = inst.num_routes, inst.num_carriers, inst.num_sites, inst.num_flows, inst.num_ports
    spot_m = inst.spot_carrier_id
    ban_set = set(banned)

    fail_rate = inst.scenario_disabled.mean(axis=0)
    sp_u_flow = inst.route_unit_cost[inst.flow_spot_route[inst.route_flow]]
    reuse_est = 0.35 * (
        np.where(inst.site_reutil[inst.route_t_dep] > 0, inst.route_truck_dep_cost, 0)
        + np.where(inst.site_reutil[inst.route_t_arr] > 0, inst.route_truck_arr_cost, 0)
    )
    car_mult = np.ones(M, dtype=np.float64)
    for m, val in u_bias.items():
        if 0 <= m < M:
            car_mult[m] = val
    c_x = (
        inst.route_unit_cost.astype(np.float64) * car_mult[inst.route_carrier]
        - reuse_est
        + fail_pen * fail_rate * np.maximum(0.0, sp_u_flow - inst.route_unit_cost)
    )
    c_e = np.repeat(inst.carrier_fixed_cost.astype(np.float64), T)
    c_obj = np.concatenate([c_x, c_e])
    n_var = R + M * T

    a_eq = csc_matrix((np.ones(R), (inst.route_flow, np.arange(R))), shape=(F, n_var))
    b_eq = inst.flow_n.astype(np.float64)

    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_vals: list[float] = []
    b_ub: list[float] = []
    row_i = 0

    for p in range(P):
        if p == inst.spot_port_id:
            continue
        r_d = np.flatnonzero(inst.route_p_dep == p)
        r_a = np.flatnonzero(inst.route_p_arr == p)
        if r_d.size or r_a.size:
            ub_rows.extend([row_i] * r_d.size)
            ub_cols.extend(r_d.tolist())
            ub_vals.extend([1.0] * r_d.size)
            ub_rows.extend([row_i] * r_a.size)
            ub_cols.extend(r_a.tolist())
            ub_vals.extend([1.0] * r_a.size)
            b_ub.append(float(inst.port_manut[p]) * 0.94)
            row_i += 1

    for m in range(M):
        if m == spot_m or m in ban_set:
            continue
        rm = np.flatnonzero(inst.route_carrier == m)
        ub_rows.extend([row_i] * rm.size)
        ub_cols.extend(rm.tolist())
        ub_vals.extend([1.0] * rm.size)
        b_ub.append(float(inst.carrier_trans[m]) * cap_frac)
        row_i += 1
        if m in forced_on:
            ub_rows.extend([row_i] * rm.size)
            ub_cols.extend(rm.tolist())
            ub_vals.extend([-1.0] * rm.size)
            b_ub.append(-float(inst.carrier_min_trans_int[m]) * 1.18)
            row_i += 1
        ub_rows.extend([row_i] * T)
        ub_cols.extend([R + m * T + t for t in range(T)])
        ub_vals.extend([1.0] * T)
        b_ub.append(float(inst.carrier_max_sites[m]))
        row_i += 1

    for f in range(F):
        nf = float(inst.flow_n[f])
        td, ta = int(inst.flow_t_dep[f]), int(inst.flow_t_arr[f])
        by_m: dict[int, list[int]] = {}
        for r in inst.flow_routes[f]:
            ri = int(r)
            m = int(inst.route_carrier[ri])
            if m != spot_m and m not in ban_set:
                by_m.setdefault(m, []).append(ri)
        for m, rs in by_m.items():
            # Couplage x <= nf * e[m, t] (avec cap optionnel < 1.0 pour encourager 2 compagnies)
            cap_f = nf * max_single_car_flow
            for t in (td, ta) if ta != td else (td,):
                ub_rows.extend([row_i] * len(rs))
                ub_cols.extend(rs)
                ub_vals.extend([1.0] * len(rs))
                ub_rows.append(row_i)
                ub_cols.append(R + m * T + t)
                ub_vals.append(-cap_f)
                b_ub.append(0.0)
                row_i += 1

    a_ub = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(row_i, n_var))
    ub_x = inst.flow_n[inst.route_flow].astype(np.float64)
    for m in ban_set:
        ub_x[inst.route_carrier == m] = 0.0
    ub_e = np.ones(M * T, dtype=np.float64)
    for m in ban_set:
        ub_e[m * T : (m + 1) * T] = 0.0
    ub_e[spot_m * T : (spot_m + 1) * T] = 0.0
    bounds = list(zip(np.zeros(n_var).tolist(), np.concatenate([ub_x, ub_e]).tolist()))

    res = linprog(c_obj, A_ub=a_ub, b_ub=np.array(b_ub, dtype=np.float64), A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return np.zeros((M, T), dtype=np.float64)
    return np.ascontiguousarray(res.x[R:].reshape(M, T), dtype=np.float64)


# =============================================================================
# Précalcul CSR enrichi des options par flux
# =============================================================================


def _build_flow_options_rich(
    instance: Instance,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construit un catalogue CSR riche de topologies valides (r1, r2) par flux."""
    spot_m, dis, u_cost, r_m, reutil = (
        instance.spot_carrier_id, instance.scenario_disabled,
        instance.route_unit_cost, instance.route_carrier, instance.site_reutil,
    )
    offsets = np.zeros(instance.num_flows + 1, dtype=np.int64)
    all_r1: list[int] = []
    all_r2: list[int] = []

    for fid in range(instance.num_flows):
        n_f, rs, r_sp = int(instance.flow_n[fid]), instance.flow_routes[fid], int(instance.flow_spot_route[fid])
        has_rd, has_ra = reutil[int(instance.flow_t_dep[fid])] > 0, reutil[int(instance.flow_t_arr[fid])] > 0
        eff = {
            int(r): int(u_cost[int(r)])
            - (int(instance.route_truck_dep_cost[int(r)]) if has_rd else 0)
            - (int(instance.route_truck_arr_cost[int(r)]) if has_ra else 0)
            for r in rs
        }
        best_sig: dict[tuple[int, int, int, bytes], int] = {}
        for r in rs:
            ri = int(r)
            sig = (int(r_m[ri]), int(instance.route_p_dep[ri]), int(instance.route_p_arr[ri]), dis[:, ri].tobytes())
            if sig not in best_sig or int(u_cost[ri]) < int(u_cost[best_sig[sig]]):
                best_sig[sig] = ri
        clean_rs = sorted(best_sig.values(), key=lambda r: int(u_cost[r]))

        opts: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()

        def _add(a: int, b: int) -> None:
            if b >= 0 and int(u_cost[a]) > int(u_cost[b]):
                a, b = b, a
            if (a, b) not in seen:
                seen.add((a, b))
                opts.append((a, b))

        invul = {r for r in clean_rs if not np.any(dis[:, r])}
        for r in clean_rs:
            if r in invul:
                _add(r, -1)

        if n_f >= 2:
            if r_sp >= 0:
                inv_c = 0
                for r in clean_rs:
                    if int(r_m[r]) == spot_m:
                        continue
                    if r not in invul:
                        _add(r, r_sp)
                    elif inv_c < 12:
                        _add(r, r_sp)
                        inv_c += 1

            reg = [r for r in clean_rs if int(r_m[r]) != spot_m]
            pairs = [
                (
                    7 * max(int(u_cost[ra]), int(u_cost[rb])) + 3 * min(int(u_cost[ra]), int(u_cost[rb])),
                    7 * max(eff[ra], eff[rb]) + 3 * min(eff[ra], eff[rb]),
                    ra, rb,
                )
                for i, ra in enumerate(reg)
                for rb in reg[i + 1 :]
                if not np.any(dis[:, ra] & dis[:, rb])
            ]
            if len(pairs) <= 300:
                for _, _, ra, rb in pairs:
                    _add(ra, rb)
            else:
                pairs.sort(key=lambda x: x[0])
                for _, _, ra, rb in pairs[:100]:
                    _add(ra, rb)
                if has_rd or has_ra:
                    for _, _, ra, rb in sorted(pairs, key=lambda x: x[1])[:30]:
                        _add(ra, rb)
                cnt_mm: dict[tuple[int, int], int] = {}
                for _, _, ra, rb in pairs:
                    ma, mb = int(r_m[ra]), int(r_m[rb])
                    km = (ma, mb) if ma <= mb else (mb, ma)
                    lim = 4 if ma == mb else 3
                    if cnt_mm.get(km, 0) < lim:
                        cnt_mm[km] = cnt_mm.get(km, 0) + 1
                        _add(ra, rb)

        for a, b in opts:
            all_r1.append(a)
            all_r2.append(b)
        offsets[fid + 1] = len(all_r1)

    return offsets, np.ascontiguousarray(all_r1, dtype=np.int64), np.ascontiguousarray(all_r2, dtype=np.int64)


# =============================================================================
# État de recherche et spécification des bassins radicaux
# =============================================================================


class _SearchState:
    """État incrémental complet (affectations flux + compteurs + réutilisation y)."""

    __slots__ = (
        "f_r1", "f_x1", "f_r2", "f_x2", "port_load", "carrier_load",
        "site_refs", "sites_used", "site_m_in", "site_m_out",
        "scen_vf", "scen_reuse", "worst_cost", "sum_cost", "pack",
    )

    def __init__(self, inst: Instance) -> None:
        nf, ns = inst.num_flows, inst.num_scenarios
        self.f_r1 = np.zeros(nf, dtype=np.int64)
        self.f_x1 = np.zeros(nf, dtype=np.int64)
        self.f_r2 = np.zeros(nf, dtype=np.int64)
        self.f_x2 = np.zeros(nf, dtype=np.int64)
        self.port_load = np.zeros((ns, inst.num_ports), dtype=np.int64)
        self.carrier_load = np.zeros((ns, inst.num_carriers), dtype=np.int64)
        self.site_refs = np.zeros((ns, inst.num_carriers, inst.num_sites), dtype=np.int32)
        self.sites_used = np.zeros((ns, inst.num_carriers), dtype=np.int64)
        self.site_m_in = np.zeros((inst.num_sites, inst.num_carriers), dtype=np.int64)
        self.site_m_out = np.zeros((inst.num_sites, inst.num_carriers), dtype=np.int64)
        self.scen_vf = np.zeros(ns, dtype=np.int64)
        self.scen_reuse = np.zeros(ns, dtype=np.int64)
        self.worst_cost = 9_000_000_000_000_000_000
        self.sum_cost = 9_000_000_000_000_000_000
        self._refresh_pack()

    def _refresh_pack(self) -> None:
        self.pack = (
            self.port_load, self.carrier_load, self.site_refs, self.sites_used,
            self.site_m_in, self.site_m_out, self.scen_vf, self.scen_reuse,
        )

    def clone(self) -> _SearchState:
        cp = _SearchState.__new__(_SearchState)
        cp.f_r1, cp.f_x1 = self.f_r1.copy(), self.f_x1.copy()
        cp.f_r2, cp.f_x2 = self.f_r2.copy(), self.f_x2.copy()
        cp.port_load, cp.carrier_load = self.port_load.copy(), self.carrier_load.copy()
        cp.site_refs, cp.sites_used = self.site_refs.copy(), self.sites_used.copy()
        cp.site_m_in, cp.site_m_out = self.site_m_in.copy(), self.site_m_out.copy()
        cp.scen_vf, cp.scen_reuse = self.scen_vf.copy(), self.scen_reuse.copy()
        cp.worst_cost, cp.sum_cost = self.worst_cost, self.sum_cost
        cp._refresh_pack()
        return cp

    def copy_from(self, other: _SearchState) -> None:
        self.f_r1[:], self.f_x1[:] = other.f_r1, other.f_x1
        self.f_r2[:], self.f_x2[:] = other.f_r2, other.f_x2
        self.port_load[:], self.carrier_load[:] = other.port_load, other.carrier_load
        self.site_refs[:], self.sites_used[:] = other.site_refs, other.sites_used
        self.site_m_in[:], self.site_m_out[:] = other.site_m_in, other.site_m_out
        self.scen_vf[:], self.scen_reuse[:] = other.scen_vf, other.scen_reuse
        self.worst_cost, self.sum_cost = other.worst_cost, other.sum_cost


class _BasinSpec:
    """Spécification d'un bassin radical w[m] et de ses biais constructifs."""

    def __init__(
        self,
        name: str,
        banned: tuple[int, ...] = (),
        forced_on: tuple[int, ...] = (),
        seed_on: tuple[int, ...] = (),
        u_bias: dict[int, float] | None = None,
        fc_bias: dict[int, float] | None = None,
        small_teu_thresh: int = 0,
        small_teu_pen: float = 0.0,
        weight: float = 1.0,
    ) -> None:
        self.name = name
        self.banned = banned
        self.forced_on = forced_on
        self.seed_on = seed_on
        self.u_bias = u_bias or {}
        self.fc_bias = fc_bias or {}
        self.small_teu_thresh = small_teu_thresh
        self.small_teu_pen = small_teu_pen
        self.weight = weight


def _build_radical_basins(inst: Instance) -> list[_BasinSpec]:
    """Construit les bassins radicaux cibles selon le diagnostic LP par instance."""
    nm = {str(c.get("name", "")): int(c["id"]) for c in inst.data.get("carriers", [])}
    lname = inst.name.lower()

    def _cid(label: str, default: int) -> int:
        if label in nm:
            return nm[label]
        return default if (0 <= default < inst.num_carriers and default != inst.spot_carrier_id) else -1

    m_J, m_E, m_A, m_G, m_B = _cid("CARRIER_J", 0), _cid("CARRIER_E", 1), _cid("CARRIER_A", 2), _cid("CARRIER_G", 3), _cid("CARRIER_B", 4)
    m_D, m_I, m_F, m_C, m_H = _cid("CARRIER_D", 5), _cid("CARRIER_I", 6), _cid("CARRIER_F", 7), _cid("CARRIER_C", 8), _cid("CARRIER_H", 9)
    has_std = all(x >= 0 for x in (m_J, m_E, m_A, m_G, m_B, m_D, m_I, m_F, m_C, m_H))

    if has_std and "reliab" in lname:
        return [
            _BasinSpec("no_ACD_GE", banned=(m_A, m_C, m_D), forced_on=(m_G, m_E), u_bias={m_G: 0.93, m_E: 0.94}, fc_bias={m_G: 0.78, m_E: 0.82}, small_teu_thresh=140, small_teu_pen=0.7, weight=1.6),
            _BasinSpec("no_CD_GE", banned=(m_C, m_D), forced_on=(m_G, m_E), u_bias={m_G: 0.92, m_E: 0.93}, fc_bias={m_G: 0.78, m_E: 0.82}, small_teu_thresh=140, small_teu_pen=0.7, weight=1.5),
            _BasinSpec("no_AD_GE", banned=(m_A, m_D), forced_on=(m_G, m_E, m_C), seed_on=(m_C,), u_bias={m_G: 0.93, m_E: 0.94, m_C: 0.92}, fc_bias={m_G: 0.80, m_E: 0.82, m_C: 0.65}, small_teu_thresh=140, small_teu_pen=0.7, weight=1.3),
            _BasinSpec("no_ACD_neutral", banned=(m_A, m_C, m_D), forced_on=(m_G, m_E), u_bias={}, fc_bias={}, small_teu_thresh=120, small_teu_pen=0.5, weight=1.4),
            _BasinSpec("no_D_allON_GE", banned=(m_D,), forced_on=(m_G, m_E), u_bias={m_G: 0.93, m_E: 0.94}, fc_bias={m_G: 0.80, m_E: 0.82}, small_teu_thresh=140, small_teu_pen=0.6, weight=1.1),
        ]

    if has_std and "strike" in lname:
        return [
            _BasinSpec("open_AC_HI", banned=(m_D,), forced_on=(m_A, m_C, m_H, m_I), seed_on=(m_A, m_C), u_bias={m_A: 0.91, m_C: 0.90, m_H: 0.91, m_I: 0.95}, fc_bias={m_A: 0.60, m_C: 0.55, m_H: 0.70}, small_teu_thresh=120, small_teu_pen=0.5, weight=1.6),
            _BasinSpec("open_A_HI", banned=(m_D, m_C), forced_on=(m_A, m_H, m_I), seed_on=(m_A,), u_bias={m_A: 0.91, m_H: 0.91, m_I: 0.95}, fc_bias={m_A: 0.60, m_H: 0.70}, small_teu_thresh=120, small_teu_pen=0.5, weight=1.5),
            _BasinSpec("open_C_HI", banned=(m_D, m_A), forced_on=(m_C, m_H, m_I), seed_on=(m_C,), u_bias={m_C: 0.90, m_H: 0.91, m_I: 0.95}, fc_bias={m_C: 0.55, m_H: 0.70}, small_teu_thresh=120, small_teu_pen=0.5, weight=1.4),
            _BasinSpec("open_AC_noDJ_HI", banned=(m_D, m_J), forced_on=(m_A, m_C, m_H, m_I), seed_on=(m_A, m_C), u_bias={m_A: 0.91, m_C: 0.90, m_H: 0.91, m_I: 0.95}, fc_bias={m_A: 0.60, m_C: 0.55, m_H: 0.70}, small_teu_thresh=120, small_teu_pen=0.6, weight=1.2),
            _BasinSpec("open_AC_allON", banned=(), forced_on=(m_A, m_C, m_H, m_I), seed_on=(m_A, m_C), u_bias={m_A: 0.92, m_C: 0.91, m_H: 0.91, m_I: 0.95}, fc_bias={m_A: 0.65, m_C: 0.60, m_H: 0.75}, small_teu_thresh=120, small_teu_pen=0.5, weight=1.1),
        ]

    if has_std and "allian" in lname:
        return [
            _BasinSpec("no_D_I_clean", banned=(m_D,), forced_on=(m_I,), u_bias={m_I: 0.93, m_G: 0.97}, fc_bias={m_I: 0.80}, small_teu_thresh=200, small_teu_pen=1.6, weight=1.5),
            _BasinSpec("no_C_I_clean", banned=(m_C,), forced_on=(m_I,), u_bias={m_I: 0.93, m_G: 0.97}, fc_bias={m_I: 0.80}, small_teu_thresh=200, small_teu_pen=1.6, weight=1.4),
            _BasinSpec("no_DC_I_clean", banned=(m_D, m_C), forced_on=(m_I,), u_bias={m_I: 0.92, m_G: 0.96, m_B: 0.97}, fc_bias={m_I: 0.75}, small_teu_thresh=200, small_teu_pen=1.5, weight=1.3),
            _BasinSpec("allON_kill200", banned=(), forced_on=(m_I,), u_bias={m_I: 0.94}, fc_bias={}, small_teu_thresh=220, small_teu_pen=2.2, weight=1.4),
            _BasinSpec("allON_clean160", banned=(), forced_on=(m_I,), u_bias={m_I: 0.95}, fc_bias={}, small_teu_thresh=160, small_teu_pen=1.2, weight=1.2),
        ]

    reg = [m for m in range(inst.num_carriers) if m != inst.spot_carrier_id]
    by_fc = sorted(reg, key=lambda m: -int(inst.carrier_fixed_cost[m]))
    by_cap = sorted(reg, key=lambda m: -int(inst.carrier_trans[m]))
    top_cap = by_cap[0] if by_cap else -1
    basins = [_BasinSpec("generic_allON", u_bias={top_cap: 0.94} if top_cap >= 0 else {}, small_teu_thresh=200, small_teu_pen=1.4, weight=1.2)]
    if by_fc:
        basins.append(_BasinSpec(f"generic_no_m{by_fc[0]}", banned=(by_fc[0],), u_bias={top_cap: 0.93} if top_cap >= 0 else {}, small_teu_thresh=180, small_teu_pen=1.2, weight=1.2))
    return basins


# =============================================================================
# Moteur Cold-Start Multi-Basin ALNS + SA + VND
# =============================================================================


class _ColdBasinALNSEngine:
    """Moteur 100 % cold-start multi-bassins (Numba @njit + SciPy HiGHS)."""

    def __init__(self, inst: Instance, manager: SolutionManager[Instance, Solution], seed: int = 42) -> None:
        self.inst = inst
        self.manager = manager
        self.rng = np.random.default_rng(seed)
        self.jit_rng = np.array([max(1, seed * 2654435761 + 31)], dtype=np.int64)

        self.opt_off, self.opt_r1, self.opt_r2 = _build_flow_options_rich(inst)
        self.inst_p = (
            inst.flow_n, inst.flow_t_dep, inst.flow_t_arr, inst.flow_spot_route,
            self.opt_off, self.opt_r1, self.opt_r2, inst.route_carrier,
            inst.route_p_dep, inst.route_p_arr, inst.route_unit_cost,
            inst.route_truck_dep_cost, inst.route_truck_arr_cost,
            inst.carrier_fixed_cost, inst.port_manut, inst.carrier_trans,
            inst.carrier_min_trans_int, inst.carrier_max_sites,
            inst.site_reutil, inst.scenario_disabled,
        )
        self.reutil_sites = np.ascontiguousarray(np.flatnonzero(inst.site_reutil > 0), dtype=np.int64)
        self.ones_m = np.ones(inst.num_carriers, dtype=np.float64)
        self.zero_mt_b = np.zeros((inst.num_carriers, inst.num_sites), dtype=np.bool_)
        self.zero_mt_f = np.zeros((inst.num_carriers, inst.num_sites), dtype=np.float64)

        spot_m = inst.spot_carrier_id
        self.flow_min_u = np.zeros(inst.num_flows, dtype=np.int64)
        self.flow_gain_pot = np.zeros(inst.num_flows, dtype=np.int64)
        self.site_total_vol = np.zeros(inst.num_sites, dtype=np.int64)
        self.flow_best_m_u = np.full((inst.num_carriers, inst.num_flows), 10**9, dtype=np.int64)
        c_sets: list[set[int]] = [set() for _ in range(inst.num_carriers)]
        self.site_flows: list[list[int]] = [[] for _ in range(inst.num_sites)]
        self.reutil_flows: list[int] = []

        for f in range(inst.num_flows):
            n_f, rs = int(inst.flow_n[f]), inst.flow_routes[f]
            r_sp = int(inst.flow_spot_route[f])
            sp_u = int(inst.route_unit_cost[r_sp]) if r_sp >= 0 else 10**9
            min_u = int(inst.route_unit_cost[rs].min())
            self.flow_min_u[f] = min_u
            self.flow_gain_pot[f] = n_f * max(0, sp_u - min_u)
            td, ta = int(inst.flow_t_dep[f]), int(inst.flow_t_arr[f])
            self.site_total_vol[td] += n_f
            self.site_total_vol[ta] += n_f
            self.site_flows[td].append(f)
            if ta != td:
                self.site_flows[ta].append(f)
            if inst.site_reutil[td] > 0 or inst.site_reutil[ta] > 0:
                self.reutil_flows.append(f)
            for r in rs:
                ri = int(r)
                m, u = int(inst.route_carrier[ri]), int(inst.route_unit_cost[ri])
                if u < self.flow_best_m_u[m, f]:
                    self.flow_best_m_u[m, f] = u
                if m != spot_m:
                    c_sets[m].add(f)

        self.carrier_flows = [np.ascontiguousarray(sorted(s), dtype=np.int64) for s in c_sets]
        self.global_best_cost: float = float("inf")
        self.submits_accepted: int = 0
        self.total_evals: int = 0
        self.basin_results: dict[str, dict[str, Any]] = {}

    def _make_guide(
        self, ban_mt: np.ndarray | None = None, u_mult: np.ndarray | None = None,
        fc_mult: np.ndarray | None = None, site_bon: np.ndarray | None = None,
        fixed_mult: float = 1.0, reuse_bonus: float = 0.0,
        small_thresh: int = 0, small_pen: float = 0.0,
    ) -> tuple:
        return (
            self.zero_mt_b if ban_mt is None else ban_mt,
            self.ones_m if u_mult is None else u_mult,
            self.ones_m if fc_mult is None else fc_mult,
            self.zero_mt_f if site_bon is None else site_bon,
            float(fixed_mult), float(reuse_bonus), int(small_thresh), float(small_pen),
        )

    def _basin_ban_mt(self, spec: _BasinSpec) -> np.ndarray:
        b = np.zeros((self.inst.num_carriers, self.inst.num_sites), dtype=np.bool_)
        for m in spec.banned:
            if 0 <= m < self.inst.num_carriers and m != self.inst.spot_carrier_id:
                b[m, :] = True
        return b

    def _basin_multipliers(self, spec: _BasinSpec, strength: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        u_m = np.ones(self.inst.num_carriers, dtype=np.float64)
        fc_m = np.ones(self.inst.num_carriers, dtype=np.float64)
        for m, val in spec.u_bias.items():
            if 0 <= m < self.inst.num_carriers:
                u_m[m] = 1.0 + strength * (val - 1.0)
        for m, val in spec.fc_bias.items():
            if 0 <= m < self.inst.num_carriers:
                fc_m[m] = 1.0 + strength * (val - 1.0)
        return u_m, fc_m

    def _weights(self, st: _SearchState, sharp: float = 0.012) -> np.ndarray:
        """Gradient exact (softmax) du potentiel LSE autour de l'état courant."""
        tot = st.scen_vf - st.scen_reuse
        wm = float(tot.max())
        ex = np.exp(np.clip((tot.astype(np.float64) - wm) / max(wm * sharp, 1.0), -40.0, 0.0)) + 1e-3
        return np.ascontiguousarray(ex / ex.sum(), dtype=np.float64)

    def _lse_score(self, st: _SearchState, tau: float = 450_000.0) -> float:
        """Potentiel lissé Log-Sum-Exp calculé hors boucle interne (5 us)."""
        tot = (st.scen_vf - st.scen_reuse).astype(np.float64)
        wm = float(tot.max())
        z = np.clip((tot - wm) / max(tau, 1.0), -40.0, 0.0)
        return wm + tau * float(math.log(float(np.exp(z).sum())))

    def _update_dual_weights(self, dual: np.ndarray, st: _SearchState, eta: float = 0.40) -> np.ndarray:
        w_st = self._weights(st, sharp=0.014)
        nxt = (1.0 - eta) * dual + eta * w_st + 1e-4
        return np.ascontiguousarray(nxt / nxt.sum(), dtype=np.float64)

    def _update_reuse(self, st: _SearchState, rounds: int = 5) -> int:
        inst = self.inst
        w, r, _, _, _ = _compute_weighted_reuse_jit(
            st.f_r1, st.f_x1, st.f_r2, st.f_x2, st.scen_vf,
            inst.route_carrier, inst.route_t_dep, inst.route_t_arr,
            inst.route_truck_dep_cost, inst.route_truck_arr_cost,
            inst.site_reutil, self.reutil_sites, inst.scenario_disabled,
            inst.num_routes, inst.num_carriers, rounds,
        )
        st.scen_reuse[:] = r
        st.worst_cost = int(w)
        st.sum_cost = int((st.scen_vf - r).sum())
        return st.worst_cost

    def _feasible(self, st: _SearchState) -> bool:
        return bool(_check_all_feasible_jit(self.inst_p, st.pack))

    def _respects_forced(self, st: _SearchState, spec: _BasinSpec) -> bool:
        for m in spec.forced_on:
            if 0 <= m < self.inst.num_carriers and st.carrier_load[:, m].min() < self.inst.carrier_min_trans_int[m]:
                return False
        return True

    def _remove_flows(self, st: _SearchState, fids: np.ndarray | list[int]) -> None:
        for fid in fids:
            fi = int(fid)
            _apply_flow_jit(fi, int(st.f_r1[fi]), int(st.f_x1[fi]), int(st.f_r2[fi]), int(st.f_x2[fi]), -1, self.inst_p, st.pack)
            st.f_x1[fi] = 0
            st.f_x2[fi] = 0

    def _to_solution(self, st: _SearchState, y_map: dict[tuple[int, int], int]) -> Solution:
        x_map: dict[int, int] = {}
        for f in range(self.inst.num_flows):
            if st.f_x1[f] > 0:
                r1 = int(st.f_r1[f])
                x_map[r1] = x_map.get(r1, 0) + int(st.f_x1[f])
            if st.f_x2[f] > 0:
                r2 = int(st.f_r2[f])
                x_map[r2] = x_map.get(r2, 0) + int(st.f_x2[f])
        return Solution(x=x_map, y=y_map)

    def _eval_exact_reuse_and_submit(
        self, st: _SearchState, milp_tl: float = 0.0
    ) -> tuple[int, dict[tuple[int, int], int]]:
        """Calcule la réutilisation exacte HiGHS et soumet via manager.submit()."""
        if not self._feasible(st):
            return 9_000_000_000_000_000_000, {}
        inst = self.inst
        w_ex, r_ex, y_map = solve_exact_minmax_reuse_highs(
            inst, st.f_r1, st.f_x1, st.f_r2, st.f_x2, st.scen_vf, milp_time_limit=milp_tl
        )
        w_j, r_j, yr1, yr2, yv = _compute_weighted_reuse_jit(
            st.f_r1, st.f_x1, st.f_r2, st.f_x2, st.scen_vf,
            inst.route_carrier, inst.route_t_dep, inst.route_t_arr,
            inst.route_truck_dep_cost, inst.route_truck_arr_cost,
            inst.site_reutil, self.reutil_sites, inst.scenario_disabled,
            inst.num_routes, inst.num_carriers, 6,
        )
        if w_j < w_ex:
            w_ex, r_ex = int(w_j), r_j
            y_map = {(int(yr1[k]), int(yr2[k])): int(yv[k]) for k in range(yr1.shape[0])}
        st.scen_reuse[:] = r_ex
        st.worst_cost = int(w_ex)
        st.sum_cost = int((st.scen_vf - r_ex).sum())

        if float(w_ex) < self.global_best_cost - 1e-9:
            sol = self._to_solution(st, y_map)
            acc, res = self.manager.submit(sol, solver_name="r2_numba_cold_alns")
            if res.feasible:
                self.global_best_cost = min(self.global_best_cost, res.cost)
                if acc:
                    self.submits_accepted += 1
        return int(w_ex), y_map

    # -------------------------------------------------------------------------
    # Réparation des seuils alpha*trans(m)
    # -------------------------------------------------------------------------

    def _try_boost_carrier(self, st: _SearchState, m: int, sc_bad: np.ndarray, ban_mt: np.ndarray) -> bool:
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        min_req = int(inst.carrier_min_trans_int[m])
        moved = False
        for f in self.carrier_flows[m]:
            if np.all(st.carrier_load[sc_bad, m] >= min_req):
                return True
            fi = int(f)
            if st.f_x2[fi] <= 0:
                continue
            r1, x1, r2, x2 = int(st.f_r1[fi]), int(st.f_x1[fi]), int(st.f_r2[fi]), int(st.f_x2[fi])
            m1, m2 = int(inst.route_carrier[r1]), int(inst.route_carrier[r2])
            if (m1 != m and m2 != m) or m1 == m2:
                continue
            nf = int(inst.flow_n[fi])
            _apply_flow_jit(fi, r1, x1, r2, x2, -1, self.inst_p, st.pack)
            lo, hi = _eval_pair_strict_interval(
                r1, r2, nf, int(inst.flow_t_dep[fi]), int(inst.flow_t_arr[fi]), -1, -1, False, self.inst_p, st.pack
            )
            nx1 = hi if m1 == m else lo
            if lo <= hi and ((m1 == m and nx1 > x1) or (m2 == m and nx1 < x1)):
                st.f_x1[fi], st.f_x2[fi] = nx1, nf - nx1
                _apply_flow_jit(fi, r1, nx1, r2, nf - nx1, 1, self.inst_p, st.pack)
                moved = True
            else:
                _apply_flow_jit(fi, r1, x1, r2, x2, 1, self.inst_p, st.pack)

        open_t = set(int(t) for t in np.flatnonzero(st.site_refs[:, m, :].max(axis=0) > 0))
        cands: list[tuple[int, int]] = []
        for f in self.carrier_flows[m]:
            fi = int(f)
            if (st.f_x1[fi] > 0 and int(inst.route_carrier[st.f_r1[fi]]) == m) or (
                st.f_x2[fi] > 0 and int(inst.route_carrier[st.f_r2[fi]]) == m
            ):
                continue
            td, ta = int(inst.flow_t_dep[fi]), int(inst.flow_t_arr[fi])
            if ban_mt[m, td] or ban_mt[m, ta]:
                continue
            uses_sp = int(inst.route_carrier[st.f_r1[fi]]) == spot_m or (
                st.f_x2[fi] > 0 and int(inst.route_carrier[st.f_r2[fi]]) == spot_m
            )
            in_open = (1 if td in open_t else 0) + (1 if ta in open_t else 0)
            cands.append((int(inst.flow_n[fi]) * (3 if uses_sp else 1) * (1 + in_open), fi))
        cands.sort(reverse=True)

        u_m = np.ones(inst.num_carriers, dtype=np.float64)
        u_m[m] = 0.84
        fc_m = np.ones(inst.num_carriers, dtype=np.float64)
        fc_m[m] = 0.25
        gp = self._make_guide(ban_mt=ban_mt, u_mult=u_m, fc_mult=fc_m)
        w = self._weights(st)

        for _, fid in cands[:105]:
            if np.all(st.carrier_load[sc_bad, m] >= min_req):
                return True
            still = np.ascontiguousarray(sc_bad[st.carrier_load[sc_bad, m] < min_req], dtype=np.int64)
            cr1, cx1, cr2, cx2 = int(st.f_r1[fid]), int(st.f_x1[fid]), int(st.f_r2[fid]), int(st.f_x2[fid])
            _apply_flow_jit(fid, cr1, cx1, cr2, cx2, -1, self.inst_p, st.pack)
            ok, br1, bx1, br2, bx2 = _find_best_boost_jit(fid, m, still, min_req, self.inst_p, st.pack, gp, w)
            if ok:
                st.f_r1[fid], st.f_x1[fid], st.f_r2[fid], st.f_x2[fid] = br1, bx1, br2, bx2
                _apply_flow_jit(fid, br1, bx1, br2, bx2, 1, self.inst_p, st.pack)
                moved = True
            else:
                _apply_flow_jit(fid, cr1, cx1, cr2, cx2, 1, self.inst_p, st.pack)
        return moved and bool(np.all(st.carrier_load[sc_bad, m] >= min_req))

    def _repair_min_trans(
        self, st: _SearchState, ban_mt: np.ndarray, forced_on: tuple[int, ...] = (), fm: float = 1.0,
    ) -> bool:
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        lban = ban_mt.copy()
        fset = set(forced_on)

        for m in forced_on:
            if m < 0 or m == spot_m or np.all(lban[m]):
                continue
            min_req = int(inst.carrier_min_trans_int[m])
            sc_bad = np.flatnonzero(st.carrier_load[:, m] < min_req)
            if sc_bad.size > 0:
                self._try_boost_carrier(st, m, sc_bad, lban)

        for att in range(28):
            under = (st.carrier_load > 0) & (st.carrier_load < inst.carrier_min_trans_int[None, :])
            if not np.any(under):
                return self._feasible(st)
            prog = False
            for m_i in np.flatnonzero(np.any(under, axis=0)):
                m = int(m_i)
                if m == spot_m:
                    continue
                sc_bad = np.flatnonzero(under[:, m])
                min_req = int(inst.carrier_min_trans_int[m])
                if m in fset or int(st.carrier_load[:, m].max()) >= int(0.32 * min_req):
                    if self._try_boost_carrier(st, m, sc_bad, lban):
                        prog = True
                        break
                fids_bad = [
                    f for f in range(inst.num_flows)
                    if (st.f_x1[f] > 0 and int(inst.route_carrier[st.f_r1[f]]) == m and np.any(~inst.scenario_disabled[sc_bad, st.f_r1[f]]))
                    or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == m and np.any(~inst.scenario_disabled[sc_bad, st.f_r2[f]]))
                ]
                if fids_bad and len(fids_bad) <= 22 and att < 12:
                    tban = lban.copy()
                    tban[m, :] = True
                    self._remove_flows(st, fids_bad)
                    arr = np.array(sorted(fids_bad, key=lambda f: -int(inst.flow_n[f])), dtype=np.int64)
                    gp = self._make_guide(ban_mt=tban, fixed_mult=fm, reuse_bonus=0.45)
                    self.total_evals += _repair_greedy_jit(
                        arr, st.f_r1, st.f_x1, st.f_r2, st.f_x2, False, 0.45, False, 0.0,
                        self.jit_rng, self.inst_p, st.pack, gp, self._weights(st),
                    )
                    prog = True
                    break
                if m in fset:
                    return False
                lban[m, :] = True
                fids_m = [
                    f for f in range(inst.num_flows)
                    if (st.f_x1[f] > 0 and int(inst.route_carrier[st.f_r1[f]]) == m)
                    or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == m)
                ]
                self._remove_flows(st, fids_m)
                arr = np.array(sorted(fids_m, key=lambda f: -int(inst.flow_n[f])), dtype=np.int64)
                gp = self._make_guide(ban_mt=lban, fixed_mult=fm, reuse_bonus=0.45)
                self.total_evals += _repair_greedy_jit(
                    arr, st.f_r1, st.f_x1, st.f_r2, st.f_x2, False, 0.45, False, 0.0,
                    self.jit_rng, self.inst_p, st.pack, gp, self._weights(st),
                )
                prog = True
                break
            if not prog:
                break
        return self._feasible(st)

    # -------------------------------------------------------------------------
    # Constructeurs Cold-Start : Oracle PL HiGHS + Hub-Graph + Bi-Phase + Regret-2
    # -------------------------------------------------------------------------

    def _select_hub_subgraph(self, m: int, k_sites: int, noise: float = 0.0) -> tuple[set[int], list[int]]:
        inst = self.inst
        edges: list[tuple[int, int, int, float]] = []
        for f in self.carrier_flows[m]:
            fi, nf = int(f), int(inst.flow_n[int(f)])
            r_sp = int(inst.flow_spot_route[fi])
            sp_u = int(inst.route_unit_cost[r_sp]) if r_sp >= 0 else 10**9
            sav = max(1.0, float(max(0, sp_u - int(self.flow_best_m_u[m, fi])) * nf))
            if noise > 0.0:
                sav *= 1.0 + float(self.rng.uniform(-noise, noise))
            td, ta = int(inst.flow_t_dep[fi]), int(inst.flow_t_arr[fi])
            if inst.site_reutil[td] > 0:
                sav *= 1.08
            if inst.site_reutil[ta] > 0:
                sav *= 1.08
            edges.append((fi, td, ta, sav))
        if not edges:
            return set(), []
        active_t = {t for _, td, ta, _ in edges for t in (td, ta)}
        while len(active_t) > k_sites:
            t_sc: dict[int, float] = {t: 0.0 for t in active_t}
            for _, td, ta, sv in edges:
                if td in active_t and ta in active_t:
                    t_sc[td] += sv
                    if ta != td:
                        t_sc[ta] += sv
            active_t.remove(min(active_t, key=lambda t: t_sc[t]))
        in_flows = [fi for fi, td, ta, _ in sorted(edges, key=lambda e: -e[3]) if td in active_t and ta in active_t]
        return active_t, in_flows

    def _seed_sensitive_carriers(
        self, st: _SearchState, spec: _BasinSpec, ban_mt: np.ndarray,
        dual_w: np.ndarray, e_lp: np.ndarray | None, noise: float = 0.08,
    ) -> set[int]:
        inst = self.inst
        placed: set[int] = set()
        if not spec.seed_on:
            return placed
        ordered_f = sorted(
            [m for m in spec.seed_on if m != inst.spot_carrier_id and not np.all(ban_mt[m])],
            key=lambda m: len(self.carrier_flows[m]),
        )
        for m in ordered_f:
            max_s, min_req = int(inst.carrier_max_sites[m]), int(inst.carrier_min_trans_int[m])
            if e_lp is not None and float(e_lp[m].max()) > 0.05:
                top_ts = np.argsort(-e_lp[m])[:max_s]
                hub_sites = {int(t) for t in top_ts if e_lp[m, int(t)] > 0.01}
                hub_flows = sorted(
                    [int(f) for f in self.carrier_flows[m] if int(inst.flow_t_dep[int(f)]) in hub_sites and int(inst.flow_t_arr[int(f)]) in hub_sites],
                    key=lambda f: -int(self.flow_gain_pot[f]),
                )
            else:
                hub_sites, hub_flows = self._select_hub_subgraph(m, max(4, max_s - 1), noise=noise)
            if not hub_flows:
                hub_sites, hub_flows = self._select_hub_subgraph(m, max(4, max_s - 1), noise=noise)
            if not hub_flows:
                continue

            u_m = np.ones(inst.num_carriers, dtype=np.float64)
            fc_m = np.ones(inst.num_carriers, dtype=np.float64)
            u_m[m], fc_m[m] = 0.78, 0.15
            sbon = np.zeros((inst.num_carriers, inst.num_sites), dtype=np.float64)
            for t in hub_sites:
                sbon[m, t] = -65_000.0
            gp = self._make_guide(ban_mt=ban_mt, u_mult=u_m, fc_mult=fc_m, site_bon=sbon, fixed_mult=0.20, reuse_bonus=0.6)
            target_vol = int(1.22 * min_req) + 200
            for fid in hub_flows:
                if fid in placed or int(inst.flow_n[fid]) <= 0:
                    continue
                if int(st.carrier_load[:, m].min()) >= target_vol:
                    break
                found, br1, bx1, br2, bx2, _, _, _, _ = _find_best_option_jit(
                    fid, -1, -1, False, 0.65, True, 0.0, self.jit_rng, self.inst_p, st.pack, gp, dual_w
                )
                if found and (int(inst.route_carrier[br1]) == m or (bx2 > 0 and int(inst.route_carrier[br2]) == m)):
                    st.f_r1[fid], st.f_x1[fid], st.f_r2[fid], st.f_x2[fid] = br1, bx1, br2, bx2
                    _apply_flow_jit(fid, br1, bx1, br2, bx2, 1, self.inst_p, st.pack)
                    placed.add(fid)
        return placed

    def _construct_cold(
        self, spec: _BasinSpec, mode: str, order: np.ndarray, dual_w: np.ndarray,
        e_lp: np.ndarray | None = None, fm: float = 1.45, head_fm: float = 0.05,
        head_n: int = 95, r_bon: float = 0.75, noise: float = 0.02, bias_strength: float = 1.0,
    ) -> _SearchState | None:
        """Construit une solution 100 % à froid guidée par l'oracle PL ``e_lp`` et ``dual_w``."""
        inst = self.inst
        st = _SearchState(inst)
        ban_mt = self._basin_ban_mt(spec)
        u_m, fc_m = self._basin_multipliers(spec, strength=bias_strength)
        sbon = np.zeros((inst.num_carriers, inst.num_sites), dtype=np.float64)
        head_ban = ban_mt.copy()

        if mode in ("lp_soft", "lp_hard") and e_lp is not None:
            for m in range(inst.num_carriers):
                if m == inst.spot_carrier_id or np.all(ban_mt[m]):
                    continue
                fc_ref = float(inst.carrier_fixed_cost[m])
                top_k = set(int(t) for t in np.argsort(-e_lp[m])[: int(inst.carrier_max_sites[m]) + 2] if e_lp[m, int(t)] > 0.02)
                for t in range(inst.num_sites):
                    ev = float(e_lp[m, t])
                    if ev > 0.02:
                        sbon[m, t] = -0.65 * fc_ref * min(1.0, ev)
                    else:
                        sbon[m, t] = 0.55 * fc_ref
                        if mode == "lp_hard" and len(top_k) >= 4 and t not in top_k:
                            head_ban[m, t] = True
        elif mode == "hub_graph":
            for m in range(inst.num_carriers):
                if m == inst.spot_carrier_id or np.all(ban_mt[m]):
                    continue
                hub_t, _ = self._select_hub_subgraph(m, int(inst.carrier_max_sites[m]), noise=0.08)
                for t in range(inst.num_sites):
                    sbon[m, t] = -35_000.0 if t in hub_t else 60_000.0

        placed = self._seed_sensitive_carriers(st, spec, ban_mt, dual_w, e_lp, noise=0.08)
        rem = np.ascontiguousarray([int(f) for f in order if int(f) not in placed], dtype=np.int64)

        if mode == "regret":
            for start in range(0, rem.shape[0], 45):
                chunk = rem[start : start + 45]
                w = dual_w if start == 0 else np.ascontiguousarray(0.50 * dual_w + 0.50 * self._weights(st, sharp=0.022), dtype=np.float64)
                in_head = start < head_n
                gp = self._make_guide(
                    ban_mt=ban_mt, u_mult=u_m, fc_mult=fc_m, site_bon=sbon,
                    fixed_mult=head_fm if in_head else fm, reuse_bonus=r_bon,
                    small_thresh=spec.small_teu_thresh, small_pen=0.0 if in_head else spec.small_teu_pen,
                )
                self.total_evals += _repair_regret_window_jit(
                    chunk, 22, st.f_r1, st.f_x1, st.f_r2, st.f_x2, False, 0.55, noise,
                    self.jit_rng, self.inst_p, st.pack, gp, w,
                )
        else:
            for start in range(0, rem.shape[0], 32):
                chunk = rem[start : start + 32]
                w = dual_w if (start == 0 and not placed) else np.ascontiguousarray(0.50 * dual_w + 0.50 * self._weights(st, sharp=0.022), dtype=np.float64)
                in_head = start < head_n
                cur_ban = head_ban if (mode == "lp_hard" and start < 128) else ban_mt
                cur_sbon = sbon if in_head else (0.35 * sbon)
                gp = self._make_guide(
                    ban_mt=cur_ban, u_mult=u_m, fc_mult=fc_m, site_bon=cur_sbon,
                    fixed_mult=head_fm if in_head else fm, reuse_bonus=r_bon,
                    small_thresh=spec.small_teu_thresh, small_pen=0.0 if in_head else spec.small_teu_pen,
                )
                self.total_evals += _repair_greedy_jit(
                    chunk, st.f_r1, st.f_x1, st.f_r2, st.f_x2, False, 0.65 if in_head else 0.45,
                    True, noise, self.jit_rng, self.inst_p, st.pack, gp, w,
                )

        if not self._repair_min_trans(st, ban_mt, forced_on=spec.forced_on, fm=1.0):
            return None
        if not self._respects_forced(st, spec):
            return None
        self._update_reuse(st, rounds=5)
        return st

    # -------------------------------------------------------------------------
    # Voisinages VND + Swaps de contrats (m, t_out) -> (m, t_in) SPOT
    # -------------------------------------------------------------------------

    def _crit_order(self, st: _SearchState) -> np.ndarray:
        inst = self.inst
        top_sc = np.argsort(st.scen_vf - st.scen_reuse)[-3:]
        exc = np.zeros(inst.num_flows, dtype=np.int64)
        for f in range(inst.num_flows):
            nf = int(inst.flow_n[f])
            if nf <= 0:
                continue
            r1, x1, r2, x2 = int(st.f_r1[f]), int(st.f_x1[f]), int(st.f_r2[f]), int(st.f_x2[f])
            u1, u2, base = int(inst.route_unit_cost[r1]), int(inst.route_unit_cost[r2]), nf * int(self.flow_min_u[f])
            es = 0
            for sc in top_sc:
                c = u1 * x1 if x2 <= 0 else (
                    u2 * nf if inst.scenario_disabled[sc, r1]
                    else (u1 * nf if inst.scenario_disabled[sc, r2] else u1 * x1 + u2 * x2)
                )
                es += max(0, c - base)
            exc[f] = es
        return np.ascontiguousarray(np.argsort(-exc), dtype=np.int64)

    def _collect_mt_stats(self, st: _SearchState) -> tuple[dict[tuple[int, int], list[int]], dict[tuple[int, int], int]]:
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        mt_f: dict[tuple[int, int], list[int]] = {}
        mt_v: dict[tuple[int, int], int] = {}
        for f in range(inst.num_flows):
            td, ta = int(inst.flow_t_dep[f]), int(inst.flow_t_arr[f])
            seen_m: dict[int, int] = {}
            if st.f_x1[f] > 0:
                m1 = int(inst.route_carrier[st.f_r1[f]])
                if m1 != spot_m:
                    seen_m[m1] = seen_m.get(m1, 0) + int(st.f_x1[f])
            if st.f_x2[f] > 0:
                m2 = int(inst.route_carrier[st.f_r2[f]])
                if m2 != spot_m:
                    seen_m[m2] = seen_m.get(m2, 0) + int(st.f_x2[f])
            for m, vol_m in seen_m.items():
                for t in (td, ta) if ta != td else (td,):
                    mt_f.setdefault((m, t), []).append(f)
                    mt_v[(m, t)] = mt_v.get((m, t), 0) + vol_m
        return mt_f, mt_v

    def _rank_spot_hubs_for_carrier(
        self, st: _SearchState, m: int, active_sites_m: set[int]
    ) -> list[tuple[int, int, list[int]]]:
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        hub_score: dict[int, int] = {}
        hub_flows: dict[int, list[int]] = {}
        for f in self.carrier_flows[m]:
            fi = int(f)
            r1, x2, r2 = int(st.f_r1[fi]), int(st.f_x2[fi]), int(st.f_r2[fi])
            nf = int(inst.flow_n[fi])
            uses_sp = int(inst.route_carrier[r1]) == spot_m or (x2 > 0 and int(inst.route_carrier[r2]) == spot_m)
            if uses_sp:
                sp_u = int(inst.route_unit_cost[int(inst.flow_spot_route[fi])])
                gain = max(1, sp_u - int(self.flow_best_m_u[m, fi])) * nf
            else:
                cur_u = int(inst.route_unit_cost[r1])
                best_mu = int(self.flow_best_m_u[m, fi])
                if cur_u <= best_mu + 450:
                    continue
                gain = (cur_u - best_mu) * nf // 2
            td, ta = int(inst.flow_t_dep[fi]), int(inst.flow_t_arr[fi])
            d_in, a_in = td in active_sites_m, ta in active_sites_m
            if (not d_in) and a_in:
                hub_score[td] = hub_score.get(td, 0) + gain * 2
                hub_flows.setdefault(td, []).append(fi)
            elif d_in and (not a_in):
                hub_score[ta] = hub_score.get(ta, 0) + gain * 2
                hub_flows.setdefault(ta, []).append(fi)
            elif (not d_in) and (not a_in):
                hub_score[td] = hub_score.get(td, 0) + gain // 2
                hub_flows.setdefault(td, []).append(fi)
                if ta != td:
                    hub_score[ta] = hub_score.get(ta, 0) + gain // 2
                    hub_flows.setdefault(ta, []).append(fi)
        ranked = [(sc, t, hub_flows[t]) for t, sc in hub_score.items() if sc > 0]
        ranked.sort(reverse=True)
        return ranked

    def _vnd_contract_swap_spot(
        self, st: _SearchState, spec: _BasinSpec, base_ban: np.ndarray,
        deadline: float, max_trials: int = 28,
    ) -> bool:
        """Swap de contrat ``(m, t_out) -> (m, t_in)`` ciblant les hubs SPOT."""
        inst = self.inst
        mt_f, mt_v = self._collect_mt_stats(st)
        by_m: dict[int, list[tuple[int, int, list[int]]]] = {}
        for (m, t), fs in mt_f.items():
            if len(fs) <= 20:
                by_m.setdefault(m, []).append((mt_v[(m, t)], t, fs))
        for m in by_m:
            by_m[m].sort(key=lambda x: x[0])

        carriers = sorted(
            by_m.keys(),
            key=lambda m: (-(1 if int(st.sites_used[:, m].max()) >= int(inst.carrier_max_sites[m]) else 0), by_m[m][0][0]),
        )
        max_rcap = int(st.scen_reuse.max()) + 1_300_000
        st_lse = self._lse_score(st, 450_000.0)
        trials = 0

        for m in carriers:
            if time.perf_counter() >= deadline or trials >= max_trials:
                break
            active_m = {t for (mm, t) in mt_f if mm == m}
            spot_hubs = self._rank_spot_hubs_for_carrier(st, m, active_m)
            for _, t_out, fids_out in by_m[m][:4]:
                if time.perf_counter() >= deadline or trials >= max_trials:
                    break
                targets: list[tuple[int, list[int]]] = [(-1, [])]
                for sc_h, t_in, fids_in in spot_hubs[:2]:
                    if sc_h > int(inst.carrier_fixed_cost[m]):
                        targets.append((t_in, fids_in[:18]))
                for t_in, fids_in in targets:
                    if time.perf_counter() >= deadline or trials >= max_trials:
                        break
                    trials += 1
                    sub = sorted(set(fids_out) | set(fids_in), key=lambda f: -int(self.flow_gain_pot[f]))
                    if not sub or len(sub) > 40:
                        continue
                    cand = st.clone()
                    self._remove_flows(cand, sub)
                    tban = base_ban.copy()
                    tban[m, t_out] = True
                    sbon = np.zeros((inst.num_carriers, inst.num_sites), dtype=np.float64)
                    if t_in >= 0:
                        sbon[m, t_in] = -140_000.0
                    gp = self._make_guide(ban_mt=tban, site_bon=sbon, fixed_mult=1.0, reuse_bonus=0.45)
                    arr = np.array(sub, dtype=np.int64)
                    w = self._weights(cand, sharp=0.012)
                    if len(sub) <= 16:
                        self.total_evals += _repair_regret_window_jit(
                            arr, 16, cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2, False, 0.35, 0.0,
                            self.jit_rng, self.inst_p, cand.pack, gp, w,
                        )
                    else:
                        self.total_evals += _repair_greedy_jit(
                            arr, cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2, False, 0.35, True, 0.0,
                            self.jit_rng, self.inst_p, cand.pack, gp, w,
                        )
                    if int(cand.scen_vf.max()) - max_rcap > st.worst_cost:
                        continue
                    if not self._feasible(cand) and not self._repair_min_trans(cand, base_ban, forced_on=spec.forced_on):
                        continue
                    if not self._respects_forced(cand, spec):
                        continue
                    if t_in >= 0:
                        rel_f = np.ascontiguousarray(sorted(set(self.site_flows[t_in]) & set(self.carrier_flows[m].tolist())), dtype=np.int64)
                        if rel_f.size > 0:
                            gp_clean = self._make_guide(ban_mt=base_ban)
                            _, ev = _vnd_relocate_pass_jit(
                                rel_f, cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2, True, 0.35, False,
                                self.inst_p, cand.pack, gp_clean, self._weights(cand, sharp=0.01),
                            )
                            self.total_evals += ev
                    self._update_reuse(cand, rounds=4)
                    cd_lse = self._lse_score(cand, 450_000.0)
                    if (
                        cand.worst_cost < st.worst_cost
                        or (cand.worst_cost <= st.worst_cost + 40_000 and cd_lse < st_lse - 35_000.0)
                        or (cand.worst_cost == st.worst_cost and cand.sum_cost < st.sum_cost)
                    ):
                        st.copy_from(cand)
                        return True
        return False

    def _vnd_swap_pairs(
        self, st: _SearchState, spec: _BasinSpec, base_ban: np.ndarray,
        deadline: float, max_pairs: int = 20,
    ) -> bool:
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        targets = [int(f) for f in self._crit_order(st)[:22] if int(inst.flow_n[f]) >= 35]
        p_rat = st.port_load.max(axis=0) / np.maximum(inst.port_manut, 1)
        p_rat[inst.spot_port_id] = 0.0
        tp = set(int(p) for p in np.flatnonzero(p_rat > 0.85))
        c_rat = st.carrier_load.max(axis=0) / np.maximum(inst.carrier_trans, 1)
        c_rat[spot_m] = 0.0
        tc = set(int(m) for m in np.flatnonzero(c_rat > 0.85))
        if not targets or (not tp and not tc):
            return False
        occ = [
            f for f in range(inst.num_flows)
            if any(
                x > 0 and (int(inst.route_p_dep[r]) in tp or int(inst.route_p_arr[r]) in tp or int(inst.route_carrier[r]) in tc)
                for r, x in ((int(st.f_r1[f]), int(st.f_x1[f])), (int(st.f_r2[f]), int(st.f_x2[f])))
            )
        ]
        gp = self._make_guide(ban_mt=base_ban)
        w, st_lse, trials = self._weights(st), self._lse_score(st, 350_000.0), 0
        for fa in targets:
            if time.perf_counter() >= deadline or trials >= max_pairs:
                break
            rs_a = inst.flow_routes[fa][:6]
            pa = set(int(inst.route_p_dep[r]) for r in rs_a) | set(int(inst.route_p_arr[r]) for r in rs_a)
            ca = set(int(inst.route_carrier[r]) for r in rs_a) - {spot_m}
            parts = [
                fb for fb in occ if fb != fa and (
                    int(inst.route_p_dep[st.f_r1[fb]]) in pa or int(inst.route_p_arr[st.f_r1[fb]]) in pa
                    or int(inst.route_carrier[st.f_r1[fb]]) in ca
                )
            ]
            self.rng.shuffle(parts)
            for fb in parts[:3]:
                if time.perf_counter() >= deadline or trials >= max_pairs:
                    break
                trials += 1
                cand = st.clone()
                self._remove_flows(cand, (fa, fb))
                self.total_evals += _repair_greedy_jit(
                    np.array([fa, fb], dtype=np.int64), cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2,
                    False, 0.35, True, 0.0, self.jit_rng, self.inst_p, cand.pack, gp, w,
                )
                if not self._feasible(cand) or not self._respects_forced(cand, spec):
                    continue
                self._update_reuse(cand, rounds=3)
                if cand.worst_cost < st.worst_cost or (
                    cand.worst_cost <= st.worst_cost and self._lse_score(cand, 350_000.0) < st_lse - 20_000.0
                ):
                    st.copy_from(cand)
                    return True
        return False

    def _vnd_n1_reuse_splits(self, st: _SearchState, deadline: float) -> bool:
        inst, imp = self.inst, False
        for fid in self.reutil_flows:
            if time.perf_counter() >= deadline or st.f_x2[fid] <= 0 or inst.flow_n[fid] < 3:
                continue
            nf = int(inst.flow_n[fid])
            r1, cx1, r2, cx2 = int(st.f_r1[fid]), int(st.f_x1[fid]), int(st.f_r2[fid]), int(st.f_x2[fid])
            td, ta = int(inst.flow_t_dep[fid]), int(inst.flow_t_arr[fid])
            msave = (2 * int(inst.route_truck_dep_cost[r2]) if inst.site_reutil[td] > 0 else 0) + (
                2 * int(inst.route_truck_arr_cost[r2]) if inst.site_reutil[ta] > 0 else 0
            )
            if int(inst.route_unit_cost[r2] - inst.route_unit_cost[r1]) > msave:
                continue
            _apply_flow_jit(fid, r1, cx1, r2, cx2, -1, self.inst_p, st.pack)
            lo, hi = _eval_pair_strict_interval(
                r1, r2, nf, td, ta, int(inst.route_carrier[r1]), int(inst.route_carrier[r2]), True, self.inst_p, st.pack
            )
            if lo >= hi:
                _apply_flow_jit(fid, r1, cx1, r2, cx2, 1, self.inst_p, st.pack)
                continue
            bx1, bw, bs, br = cx1, st.worst_cost, st.sum_cost, st.scen_reuse.copy()
            for x1c in sorted({lo, hi, (lo + hi) // 2, lo + (hi - lo) // 4, lo + 3 * (hi - lo) // 4} - {cx1}):
                st.f_x1[fid], st.f_x2[fid] = x1c, nf - x1c
                _apply_flow_jit(fid, r1, x1c, r2, nf - x1c, 1, self.inst_p, st.pack)
                wc, rc, _, _, _ = _compute_weighted_reuse_jit(
                    st.f_r1, st.f_x1, st.f_r2, st.f_x2, st.scen_vf,
                    inst.route_carrier, inst.route_t_dep, inst.route_t_arr,
                    inst.route_truck_dep_cost, inst.route_truck_arr_cost,
                    inst.site_reutil, self.reutil_sites, inst.scenario_disabled,
                    inst.num_routes, inst.num_carriers, 4,
                )
                sc = int((st.scen_vf - rc).sum())
                if wc < bw or (wc == bw and sc < bs):
                    bx1, bw, bs, br = x1c, int(wc), sc, rc.copy()
                _apply_flow_jit(fid, r1, x1c, r2, nf - x1c, -1, self.inst_p, st.pack)
            st.f_x1[fid], st.f_x2[fid] = bx1, nf - bx1
            _apply_flow_jit(fid, r1, bx1, r2, nf - bx1, 1, self.inst_p, st.pack)
            if bx1 != cx1:
                st.scen_reuse[:], st.worst_cost, st.sum_cost, imp = br, bw, bs, True
        return imp

    def _run_vnd(
        self, st: _SearchState, spec: _BasinSpec, base_ban: np.ndarray,
        deadline: float, full: bool = True, polish_n1: bool = False,
    ) -> _SearchState:
        """Descente VND locale intense avec acceptation LSE hors boucle (descente des crêtes)."""
        best_seen = st.clone()
        passes = ((0.55, 0.50, 0.015), (0.35, 0.0, 0.008), (0.0, 0.0, 0.006)) if full else ((0.45, 0.40, 0.012), (0.0, 0.0, 0.006))
        for _ in range(9 if full else 3):
            if time.perf_counter() >= deadline:
                break
            pw = st.worst_cost
            plse = self._lse_score(st, 380_000.0)
            order = self._crit_order(st)

            for wa, r_bon, sharp in passes:
                if time.perf_counter() >= deadline:
                    break
                bk = st.clone()
                bk_lse = self._lse_score(bk, 380_000.0)
                w = self._weights(st, sharp=sharp)
                gp = self._make_guide(ban_mt=base_ban, reuse_bonus=r_bon)
                mv, ev = _vnd_relocate_pass_jit(
                    order, st.f_r1, st.f_x1, st.f_r2, st.f_x2, True, wa, True,
                    self.inst_p, st.pack, gp, w,
                )
                self.total_evals += ev
                if mv > 0:
                    if not self._respects_forced(st, spec):
                        st = bk
                    else:
                        self._update_reuse(st, rounds=5)
                        if st.worst_cost < best_seen.worst_cost or (
                            st.worst_cost == best_seen.worst_cost and st.sum_cost < best_seen.sum_cost
                        ):
                            best_seen = st.clone()
                        new_lse = self._lse_score(st, 380_000.0)
                        improved = (
                            st.worst_cost < bk.worst_cost
                            or (wa > 0.0 and st.worst_cost <= bk.worst_cost + 140_000 and new_lse < bk_lse - 15_000.0)
                            or (st.worst_cost == bk.worst_cost and st.sum_cost < bk.sum_cost)
                        )
                        if not improved:
                            st = bk

            if st.worst_cost < pw or self._lse_score(st, 380_000.0) < plse - 25_000.0:
                continue
            if time.perf_counter() < deadline and self._vnd_contract_swap_spot(st, spec, base_ban, deadline, max_trials=28 if full else 10):
                if st.worst_cost < best_seen.worst_cost:
                    best_seen = st.clone()
                continue
            if full and time.perf_counter() < deadline and self._vnd_swap_pairs(st, spec, base_ban, deadline, max_pairs=20):
                if st.worst_cost < best_seen.worst_cost:
                    best_seen = st.clone()
                continue
            if polish_n1 and time.perf_counter() < deadline and self._vnd_n1_reuse_splits(st, min(deadline, time.perf_counter() + 0.55)):
                if st.worst_cost < best_seen.worst_cost:
                    best_seen = st.clone()
                continue
            break
        return best_seen if best_seen.worst_cost < st.worst_cost else st

    # -------------------------------------------------------------------------
    # 8 Opérateurs ALNS (Swaps contrats SPOT, Purge <200 TEU, Ruin massif 40-60 %)
    # -------------------------------------------------------------------------

    def _select_destroy_alns(
        self, st: _SearchState, spec: _BasinSpec, base_ban: np.ndarray,
        e_lp: np.ndarray | None, op: int,
    ) -> tuple[np.ndarray, tuple, float]:
        inst, spot_m, nf = self.inst, self.inst.spot_carrier_id, self.inst.num_flows
        ban_mt = base_ban.copy()
        u_m = np.ones(inst.num_carriers, dtype=np.float64)
        fc_m = np.ones(inst.num_carriers, dtype=np.float64)
        sbon = np.zeros((inst.num_carriers, inst.num_sites), dtype=np.float64)
        fm, r_bon, wa = 1.0, 0.55, 0.45
        s_thresh, s_pen = 0, 0.0

        if op == 0:
            # Op 0 : Swap de contrat (m, t_out) -> (m, t_in) vers hubs SPOT (1-1 ou 2-1)
            mt_f, mt_v = self._collect_mt_stats(st)
            act_ms = sorted({m for (m, _) in mt_f})
            cset: set[int] = set()
            if act_ms:
                mp = int(self.rng.choice(act_ms))
                ts_m = sorted([(mt_v[(mp, t)], t, mt_f[(mp, t)]) for (mm, t) in mt_f if mm == mp], key=lambda x: x[0])
                for _, t_out, fs_out in ts_m[: min(int(self.rng.integers(1, 3)), len(ts_m))]:
                    ban_mt[mp, t_out] = True
                    cset.update(fs_out)
                hubs = self._rank_spot_hubs_for_carrier(st, mp, {t for (mm, t) in mt_f if mm == mp})
                if hubs:
                    _, t_in, fids_in = hubs[int(self.rng.integers(0, min(len(hubs), 3)))]
                    sbon[mp, t_in] = -140_000.0
                    cset.update(fids_in[:26])
                if len(cset) < 15:
                    crit = self._crit_order(st)[:30].tolist()
                    self.rng.shuffle(crit)
                    cset.update(crit[:20])
            chosen = np.array(list(cset)[:56], dtype=np.int64)
            s_thresh, s_pen = spec.small_teu_thresh, spec.small_teu_pen * 0.6

        elif op == 1:
            # Op 1 : Purge contrats parasites (< 200 TEU) + réallocation hubs SPOT
            mt_f, mt_v = self._collect_mt_stats(st)
            parasites = sorted([(mt_v[k], k[0], k[1], fs) for k, fs in mt_f.items() if mt_v[k] < 240 and len(fs) <= 12], key=lambda x: x[0])
            cset = set()
            if parasites:
                k_pick = min(len(parasites), int(self.rng.integers(2, 6)))
                pool = parasites[: min(len(parasites), k_pick * 3)]
                touched_m: set[int] = set()
                for ii in self.rng.choice(len(pool), size=k_pick, replace=False):
                    _, m, t, fs = pool[int(ii)]
                    ban_mt[m, t] = True
                    cset.update(fs)
                    touched_m.add(m)
                for m in touched_m:
                    hubs = self._rank_spot_hubs_for_carrier(st, m, {t for (mm, t) in mt_f if mm == m})
                    if hubs:
                        _, t_in, fids_in = hubs[0]
                        sbon[m, t_in] = -130_000.0
                        cset.update(fids_in[:20])
                s_thresh, s_pen = max(200, spec.small_teu_thresh), max(1.4, spec.small_teu_pen)
                chosen = np.array(list(cset)[:64], dtype=np.int64)
            else:
                chosen = self._crit_order(st)[: int(self.rng.integers(24, 42))]
                fm = 1.15

        elif op == 2:
            # Op 2 : DESTRUCTION MASSIVE 40 à 60 % des flux (85 à 128 flux) !
            q = min(nf, max(20, int(round(float(self.rng.uniform(0.40, 0.60)) * nf))))
            wf = np.sqrt(inst.flow_n.astype(np.float64) + 30.0)
            chosen = self.rng.choice(nf, size=q, replace=False, p=wf / wf.sum())
            fm, r_bon, wa = float(self.rng.choice([0.55, 0.85, 1.0, 1.35])), float(self.rng.choice([0.5, 0.75, 0.95])), 0.60
            if e_lp is not None and self.rng.random() < 0.50:
                sbon = -60_000.0 * e_lp
            elif self.rng.random() < 0.55:
                u_m, fc_m = self._basin_multipliers(spec, strength=0.60)
            s_thresh, s_pen = spec.small_teu_thresh, spec.small_teu_pen * 0.6

        elif op == 3:
            # Op 3 : DESTRUCTION MASSIVE par cluster géographique (40 à 55 % des flux)
            target_q = int(round(float(self.rng.uniform(0.40, 0.55)) * nf))
            site_w = self.site_total_vol.astype(np.float64) + 100.0
            cset = set()
            for t in self.rng.choice(inst.num_sites, size=inst.num_sites, replace=False, p=site_w / site_w.sum()):
                cset.update(self.site_flows[int(t)])
                if len(cset) >= target_q:
                    break
            chosen = np.array(list(cset)[: min(nf, int(0.60 * nf))], dtype=np.int64)
            fm, r_bon, wa = float(self.rng.choice([0.70, 1.0, 1.35])), float(self.rng.choice([0.55, 0.85])), 0.60
            if self.rng.random() < 0.50:
                u_m, fc_m = self._basin_multipliers(spec, strength=0.50)

        elif op == 4:
            # Op 4 : Scénario pire-cas s* (flux reroutés + flux SPOT + goulots)
            s_star = int(np.argmax(st.scen_vf - st.scen_reuse))
            rer: list[tuple[int, int]] = []
            for f in range(nf):
                if st.f_x2[f] > 0 and (inst.scenario_disabled[s_star, st.f_r1[f]] or inst.scenario_disabled[s_star, st.f_r2[f]]):
                    surv = int(st.f_r2[f] if inst.scenario_disabled[s_star, st.f_r1[f]] else st.f_r1[f])
                    rer.append((int(inst.flow_n[f]) * max(1, int(inst.route_unit_cost[surv]) - int(self.flow_min_u[f])), f))
                elif int(inst.route_carrier[st.f_r1[f]]) == spot_m or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == spot_m):
                    rer.append((int(self.flow_gain_pot[f]), f))
            rer.sort(reverse=True)
            q = int(self.rng.integers(26, 54))
            cset = {f for _, f in rer[: max(12, int(0.65 * q))]}
            ext = self._crit_order(st)[:60].tolist()
            self.rng.shuffle(ext)
            for f in ext:
                if len(cset) >= q:
                    break
                cset.add(f)
            chosen = np.array(list(cset), dtype=np.int64)
            fm, r_bon, wa = 0.90, 0.60, 0.40

        elif op == 5:
            # Op 5 : Rééquilibrage massif vers compagnies cibles + capture SPOT (40 à 55 %)
            u_m, fc_m = self._basin_multipliers(spec, strength=0.90)
            target_q = int(round(float(self.rng.uniform(0.40, 0.55)) * nf))
            cset = {
                f for f in range(nf)
                if int(inst.route_carrier[st.f_r1[f]]) == spot_m
                or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == spot_m)
            }
            other = [f for f in range(nf) if f not in cset and int(inst.route_carrier[st.f_r1[f]]) not in spec.u_bias]
            self.rng.shuffle(other)
            for f in other:
                if len(cset) >= target_q:
                    break
                cset.add(f)
            if len(cset) < target_q:
                rem_f = [f for f in range(nf) if f not in cset]
                self.rng.shuffle(rem_f)
                cset.update(rem_f[: target_q - len(cset)])
            chosen = np.array(list(cset)[: min(nf, target_q)], dtype=np.int64)
            fm, r_bon, wa = 0.80, 0.65, 0.60

        elif op == 6 and self.reutil_sites.size > 0:
            # Op 6 : Synergie réutilisation (2 à 4 hubs reutil)
            cset = set()
            for tp in self.rng.choice(self.reutil_sites, size=min(int(self.rng.integers(2, 5)), self.reutil_sites.size), replace=False):
                cset.update(self.site_flows[int(tp)])
            chosen = np.array(list(cset)[:60], dtype=np.int64)
            r_bon, wa = 1.0, 0.45

        else:
            # Op 7 : Consolidation multi-compagnies sur sites fragmentés (>= 3 compagnies)
            cps = (st.site_refs[:, :spot_m, :].max(axis=0) > 0).sum(axis=0)
            mt = np.flatnonzero(cps >= 3)
            if mt.size > 0:
                cset = set()
                for tp in self.rng.choice(mt, size=min(int(self.rng.integers(2, 4)), mt.size), replace=False):
                    cset.update(self.site_flows[int(tp)])
                chosen = np.array(list(cset)[:62], dtype=np.int64)
                fm = float(self.rng.choice([1.6, 2.2, 2.8]))
                s_thresh, s_pen = max(180, spec.small_teu_thresh), max(1.2, spec.small_teu_pen)
            else:
                chosen = self.rng.choice(nf, size=min(int(self.rng.integers(25, 45)), nf), replace=False)

        gp = self._make_guide(
            ban_mt=ban_mt, u_mult=u_m, fc_mult=fc_m, site_bon=sbon,
            fixed_mult=fm, reuse_bonus=r_bon, small_thresh=s_thresh, small_pen=s_pen,
        )
        return np.ascontiguousarray(chosen, dtype=np.int64), gp, wa

    # -------------------------------------------------------------------------
    # Boucle ALNS + Recuit Simulé dédiée à un bassin
    # -------------------------------------------------------------------------

    def _run_basin_alns(
        self, spec: _BasinSpec, init_states: list[_SearchState], dual_w: np.ndarray,
        e_lp: np.ndarray | None, budget_s: float, hard_dl: float,
    ) -> tuple[_SearchState, int, dict[tuple[int, int], int]]:
        t0 = time.perf_counter()
        dl = min(hard_dl, t0 + budget_s)
        base_ban = self._basin_ban_mt(spec)

        elite = sorted(init_states, key=lambda s: s.worst_cost)[:5]
        best_st = elite[0].clone()
        best_cost, best_y = self._eval_exact_reuse_and_submit(best_st, milp_tl=0.0)
        dual = self._update_dual_weights(dual_w, best_st, eta=0.35)

        cur = best_st.clone()
        cur_c = float(cur.worst_cost)
        alns_bud = max(0.5, dl - time.perf_counter())
        start_t = max(-max(cur_c, 1.0) * 0.008 / math.log(0.40), 1.0)
        end_t = max(start_t * 2e-3, 1.0)

        nd, nr = 8, 3
        dw = np.array([1.8, 1.4, 1.6, 1.3, 1.5, 1.3, 1.0, 1.1], dtype=np.float64)
        rw = np.array([1.2, 1.4, 1.1], dtype=np.float64)
        ds, rs = np.zeros(nd), np.zeros(nr)
        du, ru = np.zeros(nd, dtype=np.int64), np.zeros(nr, dtype=np.int64)
        stag, reheat, iters = 0, 0.0, 0
        nf = self.inst.num_flows

        while time.perf_counter() < dl:
            now = time.perf_counter()
            prog = min((now - t0) / alns_bud, 1.0)
            temp = max(start_t * ((end_t / start_t) ** prog), reheat)
            reheat *= 0.975

            di = int(self.rng.choice(nd, p=dw / dw.sum()))
            ri = int(self.rng.choice(nr, p=rw / rw.sum()))
            du[di] += 1
            ru[ri] += 1

            dest, gp_dest, wa = self._select_destroy_alns(cur, spec, base_ban, e_lp, di)
            if dest.size == 0:
                continue

            cand = cur.clone()
            self._remove_flows(cand, dest)
            w_cur = self._weights(cand, sharp=0.014)
            w = np.ascontiguousarray(0.45 * dual + 0.55 * w_cur, dtype=np.float64) if dest.size >= 60 else w_cur

            if ri == 0:
                ord_d = dest[np.argsort(-self.flow_gain_pot[dest])]
                self.total_evals += _repair_greedy_jit(
                    ord_d, cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2, False, wa, True, 0.0,
                    self.jit_rng, self.inst_p, cand.pack, gp_dest, w,
                )
            elif ri == 1:
                ord_d = dest[np.argsort(-self.flow_gain_pot[dest])]
                win = 20 if ord_d.size > 36 else int(ord_d.size)
                self.total_evals += _repair_regret_window_jit(
                    ord_d, win, cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2, False, wa, 0.015,
                    self.jit_rng, self.inst_p, cand.pack, gp_dest, w,
                )
            else:
                d_sh = dest.copy()
                self.rng.shuffle(d_sh)
                self.total_evals += _repair_greedy_jit(
                    d_sh, cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2, False, wa, False, 0.04,
                    self.jit_rng, self.inst_p, cand.pack, gp_dest, w,
                )

            if not self._repair_min_trans(cand, base_ban, forced_on=spec.forced_on, fm=1.0) or not self._respects_forced(cand, spec):
                iters += 1
                stag += 1
                continue

            self._update_reuse(cand, rounds=4)
            if cand.worst_cost < cur_c * 1.035 or di in (0, 1, 2, 3, 5):
                cand = self._run_vnd(cand, spec, base_ban, min(dl, time.perf_counter() + (0.28 if di in (2, 3, 5) else 0.18)), full=False)

            sa_tau = max(300_000.0, 750_000.0 * (1.0 - 0.60 * prog))
            cur_e = 0.65 * float(cur.worst_cost) + 0.35 * self._lse_score(cur, sa_tau)
            cand_e = 0.65 * float(cand.worst_cost) + 0.35 * self._lse_score(cand, sa_tau)
            cc = float(cand.worst_cost)
            delta = cand_e - cur_e
            acc, rew = False, 0.0
            if delta < -1e-9 or cc < cur_c - 1e-9:
                acc, rew = True, 5.0
            elif temp > 1e-6 and delta < 35.0 * temp and self.rng.random() < math.exp(-delta / temp):
                acc, rew = True, 1.0

            new_best = False
            if acc:
                cur, cur_c = cand, cc
                dual = self._update_dual_weights(dual, cur, eta=0.15)
                if cur_c < float(best_cost) * 1.007:
                    pol = self._run_vnd(cur.clone(), spec, base_ban, min(dl, time.perf_counter() + 0.55), full=True)
                    ec, ey = self._eval_exact_reuse_and_submit(pol, milp_tl=0.0)
                    if float(ec) < cur_c:
                        cur, cur_c = pol, float(ec)
                    if ec < best_cost:
                        best_cost, best_y = ec, ey
                        best_st = pol.clone()
                        new_best, rew, stag = True, 14.0, 0
                        elite.append(pol.clone())
                        elite.sort(key=lambda s: s.worst_cost)
                        elite = elite[:5]

            if not new_best:
                stag += 1
                if stag % 45 == 0:
                    if self.rng.random() < 0.45 and time.perf_counter() + 1.0 < dl:
                        keys = -self.flow_gain_pot.astype(np.float64) * self.rng.uniform(0.80, 1.20, size=nf)
                        ord_r = np.ascontiguousarray(np.argsort(keys), dtype=np.int64)
                        rmode = str(self.rng.choice(["lp_soft", "lp_hard", "seeded_greedy"]))
                        rst = self._construct_cold(
                            spec, mode=rmode, order=ord_r, dual_w=dual, e_lp=e_lp,
                            fm=float(self.rng.choice([1.2, 1.5, 1.8])), head_fm=float(self.rng.choice([0.02, 0.08, 0.15])),
                            head_n=int(self.rng.integers(80, 125)), r_bon=0.75, noise=0.03,
                            bias_strength=float(self.rng.choice([0.5, 0.9, 1.1])),
                        )
                        if rst is not None:
                            rst = self._run_vnd(rst, spec, base_ban, min(dl, time.perf_counter() + 0.45), full=True)
                            ec, ey = self._eval_exact_reuse_and_submit(rst, milp_tl=0.0)
                            dual = self._update_dual_weights(dual, rst, eta=0.30)
                            cur, cur_c = rst, float(ec)
                            if ec < best_cost:
                                best_cost, best_y = ec, ey
                                best_st = rst.clone()
                                elite.append(rst.clone())
                                elite.sort(key=lambda s: s.worst_cost)
                                elite = elite[:5]
                            reheat = start_t * 0.45
                            continue
                    pick = elite[int(self.rng.integers(0, len(elite)))] if (elite and self.rng.random() < 0.5) else best_st
                    cur, cur_c, reheat = pick.clone(), float(pick.worst_cost), start_t * 0.45

            ds[di] += rew
            rs[ri] += rew
            iters += 1
            if iters % 30 == 0:
                for i in range(nd):
                    if du[i] > 0:
                        dw[i] = max(0.20, 0.72 * dw[i] + 0.28 * (ds[i] / du[i]))
                for i in range(nr):
                    if ru[i] > 0:
                        rw[i] = max(0.20, 0.72 * rw[i] + 0.28 * (rs[i] / ru[i]))
                ds[:] = 0.0
                rs[:] = 0.0
                du[:] = 0
                ru[:] = 0

        return best_st, best_cost, best_y

    # -------------------------------------------------------------------------
    # Diagnostic & sauvegarde des bassins alternatifs distincts
    # -------------------------------------------------------------------------

    def _basin_summary(self, st: _SearchState, cost: int) -> dict[str, Any]:
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        x_nom = np.zeros(inst.num_routes, dtype=np.int64)
        for f in range(inst.num_flows):
            if st.f_x1[f] > 0:
                x_nom[int(st.f_r1[f])] += int(st.f_x1[f])
            if st.f_x2[f] > 0:
                x_nom[int(st.f_r2[f])] += int(st.f_x2[f])
        active_carriers: list[str] = []
        vols: dict[str, int] = {}
        for m in range(inst.num_carriers):
            cname = str(inst.data["carriers"][m].get("name", f"M{m}"))
            v = int(x_nom[inst.route_carrier == m].sum())
            vols[cname] = v
            if m != spot_m and v > 0:
                active_carriers.append(cname.replace("CARRIER_", ""))
        _, mt_v = self._collect_mt_stats(st)
        return {
            "cost": int(cost),
            "active_w": "".join(sorted(active_carriers)),
            "spot_teu": int(vols.get("SPOT", 0)),
            "total_slots": len(mt_v),
            "small_lt200": sum(1 for v in mt_v.values() if v < 200),
            "vols": vols,
        }

    def _save_cold_basin(
        self, spec: _BasinSpec, st: _SearchState, y_map: dict[tuple[int, int], int], cost: int
    ) -> None:
        out_dir = Path("runs/cold_basins")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"r2_numba_cold_alns_{self.inst.name}_{spec.name}_{int(cost)}.json"
        sol = self._to_solution(st, y_map)
        if self.manager.adapter.check_solution(self.inst, sol).feasible:
            self.manager.adapter.write_solution(self.inst, sol, out_path)

    # -------------------------------------------------------------------------
    # Orchestration complète : Phase 0 Oracle PL -> Phase 1 Cold -> Phase 2 ALNS -> Phase 3 Polish
    # -------------------------------------------------------------------------

    def run(self, time_limit: float = 180.0) -> None:
        """Exécute la recherche 100 % cold-start multi-bassins."""
        inst = self.inst
        t0 = time.perf_counter()
        hard_dl = t0 + max(3.0, time_limit - 1.2)
        basins = _build_radical_basins(inst)

        # Phase 0 : Oracle PL HiGHS rapide (~0.13s/bassin) pour guider les hubs coordonnés
        basin_lp1: dict[str, np.ndarray] = {}
        basin_lp2: dict[str, np.ndarray] = {}
        for spec in basins:
            if time.perf_counter() >= hard_dl - 2.0:
                break
            basin_lp1[spec.name] = _solve_basin_lp_site_guide(
                inst, spec.banned, spec.forced_on, spec.u_bias, fail_pen=0.40, cap_frac=0.90, max_single_car_flow=1.0
            )
            if time_limit >= 35.0:
                basin_lp2[spec.name] = _solve_basin_lp_site_guide(
                    inst, spec.banned, spec.forced_on, spec.u_bias, fail_pen=0.75, cap_frac=0.84, max_single_car_flow=0.75
                )

        nf = inst.num_flows
        ord_gain = np.ascontiguousarray(np.argsort(-self.flow_gain_pot), dtype=np.int64)
        ord_vol = np.ascontiguousarray(np.argsort(-inst.flow_n), dtype=np.int64)
        ord_hub = np.ascontiguousarray(
            np.argsort([-int(self.site_total_vol[int(inst.flow_t_dep[f])] + self.site_total_vol[int(inst.flow_t_arr[f])] + 4 * inst.flow_n[f]) for f in range(nf)]),
            dtype=np.int64,
        )
        ord_reut = np.ascontiguousarray(
            np.argsort([-(10**9 * int(inst.site_reutil[int(inst.flow_t_dep[f])] > 0) + 10**9 * int(inst.site_reutil[int(inst.flow_t_arr[f])] > 0) + int(self.flow_gain_pot[f])) for f in range(nf)]),
            dtype=np.int64,
        )

        # Phase 1 : Génération multi-start à froid sur TOUS les bassins radicaux
        p1_dl = min(hard_dl - 2.0, t0 + max(4.0, 0.25 * time_limit))
        basin_pools: dict[str, list[_SearchState]] = {b.name: [] for b in basins}
        basin_best: dict[str, tuple[_SearchState, int, dict[tuple[int, int], int]]] = {}
        basin_duals: dict[str, np.ndarray] = {
            b.name: np.full(inst.num_scenarios, 1.0 / inst.num_scenarios, dtype=np.float64) for b in basins
        }

        # (mode, ordre, lp_idx, fm_tail, head_fm, head_n, r_bon, noise, bias_strength)
        recipes = [
            ("lp_soft", ord_gain, 1, 1.40, 0.04, 105, 0.75, 0.00, 1.00),
            ("lp_hard", ord_gain, 2, 1.40, 0.04, 110, 0.75, 0.01, 0.90),
            ("seeded_greedy", ord_vol, 1, 1.45, 0.05, 100, 0.75, 0.02, 0.85),
            ("regret", ord_gain, 1, 1.35, 0.08, 85, 0.75, 0.02, 0.90),
            ("lp_soft", ord_hub, 2, 1.50, 0.06, 95, 0.85, 0.02, 0.95),
            ("seeded_greedy", ord_reut, 1, 1.40, 0.05, 100, 0.95, 0.03, 0.70),
        ]

        for r_idx, (mode, order, lp_idx, fm, hfm, hn, rb, nz, bstr) in enumerate(recipes):
            if r_idx >= 1 and time.perf_counter() >= p1_dl:
                break
            for spec in basins:
                if r_idx >= 1 and time.perf_counter() >= p1_dl:
                    break
                if time.perf_counter() >= hard_dl - 1.5:
                    break
                e_lp = basin_lp2.get(spec.name, basin_lp1.get(spec.name)) if lp_idx == 2 else basin_lp1.get(spec.name)
                ord_use = order
                if r_idx >= 4:
                    keys = -self.flow_gain_pot.astype(np.float64) * self.rng.uniform(0.85, 1.15, size=nf)
                    ord_use = np.ascontiguousarray(np.argsort(keys), dtype=np.int64)
                stc = self._construct_cold(
                    spec, mode=mode, order=ord_use, dual_w=basin_duals[spec.name], e_lp=e_lp,
                    fm=fm, head_fm=hfm, head_n=hn, r_bon=rb, noise=nz, bias_strength=bstr,
                )
                if stc is None:
                    continue
                base_ban = self._basin_ban_mt(spec)
                vnd_t = 0.55 if time_limit >= 45.0 else 0.25
                stc = self._run_vnd(stc, spec, base_ban, min(hard_dl - 1.0, time.perf_counter() + vnd_t), full=True)
                ec, ey = self._eval_exact_reuse_and_submit(stc, milp_tl=0.0)
                basin_duals[spec.name] = self._update_dual_weights(basin_duals[spec.name], stc, eta=0.40)
                basin_pools[spec.name].append(stc)
                if spec.name not in basin_best or ec < basin_best[spec.name][1]:
                    basin_best[spec.name] = (stc.clone(), ec, ey)

        if not basin_best:
            st_sp = _SearchState(inst)
            for f in range(nf):
                r_sp = int(inst.flow_spot_route[f])
                st_sp.f_r1[f], st_sp.f_x1[f], st_sp.f_r2[f], st_sp.f_x2[f] = r_sp, int(inst.flow_n[f]), r_sp, 0
            _rebuild_state_jit(st_sp.f_r1, st_sp.f_x1, st_sp.f_r2, st_sp.f_x2, self.inst_p, st_sp.pack)
            ec, ey = self._eval_exact_reuse_and_submit(st_sp, milp_tl=0.0)
            basin_best[basins[0].name] = (st_sp, ec, ey)
            basin_pools[basins[0].name].append(st_sp)

        # Phase 2 : Tournoi ALNS + Recuit Simulé + VND sur les meilleurs bassins radicaux
        rem_total = max(0.5, hard_dl - time.perf_counter())
        p3_reserve = min(9.0, 0.11 * time_limit)
        p2_budget = max(0.5, rem_total - p3_reserve)

        viable = sorted([b for b in basins if b.name in basin_best], key=lambda b: basin_best[b.name][1])
        active_basins = viable[:4]
        raw_w = [b.weight * (1.45 if idx == 0 else (1.10 if idx == 1 else 0.78)) for idx, b in enumerate(active_basins)]
        sum_w = max(sum(raw_w), 1e-9)

        for spec, bw in zip(active_basins, raw_w):
            rem_now = hard_dl - p3_reserve - time.perf_counter()
            if rem_now <= 0.4:
                break
            b_alloc = min(rem_now, p2_budget * (bw / sum_w))
            if b_alloc < 0.4:
                continue
            bst, bcost, by = self._run_basin_alns(
                spec, basin_pools[spec.name], basin_duals[spec.name],
                basin_lp1.get(spec.name), b_alloc, hard_dl - p3_reserve,
            )
            if bcost < basin_best[spec.name][1]:
                basin_best[spec.name] = (bst.clone(), bcost, by)

        # Phase 3 : Polissage VND complet + N1 splits + HiGHS MILP exact sur top-3 bassins
        ranked_final = sorted([(basin_best[b.name][1], b) for b in basins if b.name in basin_best], key=lambda x: x[0])
        for rank_i, (_, spec) in enumerate(ranked_final[:3]):
            rem_f = hard_dl - time.perf_counter()
            if rem_f <= 0.3:
                break
            st_f, c_f, _ = basin_best[spec.name]
            base_ban = self._basin_ban_mt(spec)
            vnd_slice = min(rem_f * 0.55, 2.2 if rank_i == 0 else 1.0)
            st_f = self._run_vnd(st_f.clone(), spec, base_ban, time.perf_counter() + vnd_slice, full=True, polish_n1=True)
            milp_tl = min(max(0.2, hard_dl - time.perf_counter() - 0.1), 1.5 if rank_i == 0 else 0.7)
            ec, ey = self._eval_exact_reuse_and_submit(st_f, milp_tl=milp_tl)
            if ec <= c_f:
                basin_best[spec.name] = (st_f, ec, ey)

        saved_sigs: set[tuple[str, int]] = set()
        print(
            f"[r2_numba_cold_alns] {inst.name} ({time.perf_counter() - t0:.1f}s, "
            f"evals={self.total_evals:,}, accepted={self.submits_accepted}) :"
        )
        for _, spec in sorted([(basin_best[b.name][1], b) for b in basins if b.name in basin_best], key=lambda x: x[0]):
            st_f, c_f, y_f = basin_best[spec.name]
            info = self._basin_summary(st_f, c_f)
            self.basin_results[spec.name] = info
            sig = (info["active_w"], int(c_f))
            if sig not in saved_sigs:
                saved_sigs.add(sig)
                self._save_cold_basin(spec, st_f, y_f, c_f)
            print(
                f"  - {spec.name:<16} cost={c_f:>11,d} | w=[{info['active_w']:<10}] "
                f"| SPOT={info['spot_teu']:>5d} | slots={info['total_slots']:>3d} "
                f"(<200={info['small_lt200']:>2d}) "
                f"| G={info['vols'].get('CARRIER_G', 0):>5d} "
                f"E={info['vols'].get('CARRIER_E', 0):>5d} "
                f"H={info['vols'].get('CARRIER_H', 0):>5d} "
                f"I={info['vols'].get('CARRIER_I', 0):>5d} "
                f"A={info['vols'].get('CARRIER_A', 0):>5d} "
                f"C={info['vols'].get('CARRIER_C', 0):>5d}"
            )


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 180.0,
    seed: int = 42,
) -> None:
    """Point d'entrée du solveur cold-start multi-bassins Numba ALNS+SA+VND."""
    engine = _ColdBasinALNSEngine(instance, manager, seed=seed)
    engine.run(time_limit=time_limit)
