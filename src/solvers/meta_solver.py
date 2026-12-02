"""Métaheuristique haute vitesse Numba + Réutilisation pire-cas exacte (KIRO 2026).

Combine :
1. Précalcul CSR par flux des topologies valides (routes invulnérables, paires régulières
   diversifiées par compagnies/ports/coût post-réutilisation, secours SPOT) ;
2. État incrémental exact ``O(S)`` compilé Numba ``@njit`` (charges ports/compagnies,
   références ``(compagnie, site)``, volumes entrants/sortants pour synergie ``y`` en
   ``O(1)``, coûts par scénario et intervalle exact ``[lo, hi]`` de split ``x1``) ;
3. Réutilisation ``y`` orientée pire-cas : heuristique rapide à poids multiplicatifs en
   ``@njit`` + résolution exacte PL/PLNE HiGHS sur les candidats proches du record ;
4. Multi-start constructif bi-phase (ouverture de toutes les compagnies rentables sur
   les hubs puis consolidation fixe, réparation des seuils ``alpha*trans`` par boost
   Numba ou drainage ciblé) + warm-start depuis le meilleur connu ;
5. Intensification VND (relocalisation complète N1/N2, fermeture/swap de slots ``(m,t)``
   N3, réveil de compagnies dormantes avec réoptimisation globale, échanges sur goulots,
   splits réutilisation) + ALNS/Recuit Simulé à 8 destructions ciblées et 3 réparations.
"""

from __future__ import annotations

import math
import time

from numba import njit
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution


# =============================================================================
# Noyaux Numba @njit compacts (tuples d'arrays dépaquetés sans surcoût LLVM)
# inst_p = (flow_n, flow_t_dep, flow_t_arr, flow_spot, opt_off, opt_r1, opt_r2,
#           r_car, r_pd, r_pa, r_u, r_td_c, r_ta_c, c_fc, p_man, c_tr, c_min,
#           c_maxs, s_reut, dis)
# st_p   = (port_load, carrier_load, site_refs, sites_used, site_in, site_out,
#           scen_vf, scen_reuse)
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
    """Met à jour les compteurs de sites actifs et les coûts fixes pour (s, m)."""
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

    # Agrège les <= 4 ports uniques de la paire et leurs multiplicités c1, c2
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
def _score_candidate_jit(
    r1: int, x1: int, r2: int, x2: int, n_f: int, t_d: int, t_a: int,
    fixed_mult: float, reuse_bonus: float, prefer_m: int,
    inst_p: tuple, st_p: tuple, scen_weights: np.ndarray,
) -> tuple[int, int, float]:
    """Calcule (max_total, sum_total, weighted_total) après ajout du candidat."""
    r_car, r_u, c_fc, dis = inst_p[7], inst_p[10], inst_p[13], inst_p[19]
    site_refs, scen_vf, scen_reuse = st_p[2], st_p[6], st_p[7]
    num_s = scen_vf.shape[0]
    diff_t = t_a != t_d

    m1, u1 = r_car[r1], r_u[r1]
    fc1 = 0 if m1 == prefer_m else int(c_fc[m1] * fixed_mult)
    if m1 == prefer_m:
        u1 = int(u1 * 0.86)
    cred1 = _route_reuse_credit(r1, x1, t_d, t_a, reuse_bonus, inst_p, st_p)

    max_c, sum_c, w_c = -1, 0, 0.0
    if x2 <= 0:
        v_add = u1 * x1 - cred1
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
        m2, u2 = r_car[r2], r_u[r2]
        fc2 = 0 if m2 == prefer_m else int(c_fc[m2] * fixed_mult)
        if m2 == prefer_m:
            u2 = int(u2 * 0.86)
        same_m = m1 == m2
        cred2 = _route_reuse_credit(r2, x2, t_d, t_a, reuse_bonus, inst_p, st_p)
        v_both = u1 * x1 + u2 * x2 - cred1 - cred2
        v_1, v_2 = u1 * n_f - cred1, u2 * n_f - cred2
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
    fid: int, old_m1: int, old_m2: int, ban_mask: np.ndarray, check_min: bool,
    fixed_mult: float, reuse_bonus: float, prefer_m: int, use_weighted: bool,
    noise_scale: float, rng_state: np.ndarray, inst_p: tuple, st_p: tuple,
    scen_weights: np.ndarray,
) -> tuple[bool, int, int, int, int, int, int, float, float]:
    """Trouve la meilleure option (et 2e meilleur score pour regret-2) pour ``fid``."""
    flow_n, flow_td, flow_ta = inst_p[0], inst_p[1], inst_p[2]
    opt_off, opt_r1, opt_r2, r_car = inst_p[4], inst_p[5], inst_p[6], inst_p[7]
    n_f, t_d, t_a = flow_n[fid], flow_td[fid], flow_ta[fid]

    found = False
    br1, bx1, br2, bx2 = -1, 0, -1, 0
    bmax = 9_000_000_000_000_000_000
    bsum = 9_000_000_000_000_000_000
    bkey, skey = 1e30, 1e30
    seed_v = rng_state[0]

    for idx in range(opt_off[fid], opt_off[fid + 1]):
        r1, r2 = opt_r1[idx], opt_r2[idx]
        m1 = r_car[r1]
        if ban_mask[m1]:
            continue
        if r2 < 0:
            if not _eval_single_strict(r1, n_f, t_d, t_a, old_m1, old_m2, check_min, inst_p, st_p):
                continue
            x1c, x2c, r2c = n_f, 0, r1
        else:
            m2 = r_car[r2]
            if ban_mask[m2]:
                continue
            lo, hi = _eval_pair_strict_interval(
                r1, r2, n_f, t_d, t_a, old_m1, old_m2, check_min, inst_p, st_p
            )
            if lo > hi:
                continue
            x1c = lo if (prefer_m >= 0 and m2 == prefer_m and m1 != prefer_m) else hi
            x2c, r2c = n_f - x1c, r2

        mc, sc, wc = _score_candidate_jit(
            r1, x1c, r2c, x2c, n_f, t_d, t_a, fixed_mult, reuse_bonus, prefer_m,
            inst_p, st_p, scen_weights,
        )
        key = (0.65 * float(mc) + 0.35 * wc) if use_weighted else float(mc)
        if noise_scale > 0.0:
            seed_v = (seed_v * 6364136223846793005 + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
            key *= 1.0 + noise_scale * (float(seed_v & 0xFFFFFF) / 16777216.0 - 0.5)

        better = (
            (not found)
            or ((use_weighted or noise_scale > 0.0) and key < bkey)
            or ((not use_weighted and noise_scale <= 0.0) and (mc < bmax or (mc == bmax and sc < bsum)))
        )
        if better:
            if found and bkey < skey:
                skey = bkey
            found = True
            br1, bx1, br2, bx2, bmax, bsum, bkey = r1, x1c, r2c, x2c, mc, sc, key
        elif key < skey:
            skey = key

    rng_state[0] = seed_v
    return found, br1, bx1, br2, bx2, bmax, bsum, bkey, skey


@njit(cache=True)
def _find_best_boost_jit(
    fid: int, target_m: int, still_bad: np.ndarray, min_req: int, ban_mask: np.ndarray,
    inst_p: tuple, st_p: tuple, scen_weights: np.ndarray,
) -> tuple[bool, int, int, int, int]:
    """Trouve en Numba la meilleure option sur ``target_m`` réduisant son déficit."""
    flow_n, flow_td, flow_ta = inst_p[0], inst_p[1], inst_p[2]
    opt_off, opt_r1, opt_r2, r_car, dis = inst_p[4], inst_p[5], inst_p[6], inst_p[7], inst_p[19]
    car_load = st_p[1]
    n_f, t_d, t_a = flow_n[fid], flow_td[fid], flow_ta[fid]
    n_bad = still_bad.shape[0]
    found, best_red, best_mc = False, 0, 9_000_000_000_000_000_000
    br1, bx1, br2, bx2 = -1, 0, -1, 0

    for idx in range(opt_off[fid], opt_off[fid + 1]):
        r1, r2 = opt_r1[idx], opt_r2[idx]
        m1 = r_car[r1]
        m2 = r_car[r2] if r2 >= 0 else -1
        if (m1 != target_m and m2 != target_m) or ban_mask[m1] or (r2 >= 0 and ban_mask[m2]):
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
        mc, _, _ = _score_candidate_jit(
            r1, x1c, r2c, x2c, n_f, t_d, t_a, 1.0, 0.0, target_m, inst_p, st_p, scen_weights
        )
        if (not found) or red > best_red or (red == best_red and mc < best_mc):
            found, best_red, best_mc = True, red, mc
            br1, bx1, br2, bx2 = r1, x1c, r2c, x2c
    return found, br1, bx1, br2, bx2


@njit(cache=True)
def _find_best_wake_option_jit(
    fid: int, target_m: int, old_m1: int, old_m2: int, ban_mask: np.ndarray,
    reuse_bonus: float, inst_p: tuple, st_p: tuple, scen_weights: np.ndarray,
) -> tuple[bool, int, int, int, int, int]:
    """Trouve la meilleure option faisable utilisant ``target_m`` sans casser les autres c_min."""
    flow_n, flow_td, flow_ta = inst_p[0], inst_p[1], inst_p[2]
    opt_off, opt_r1, opt_r2, r_car, c_min = inst_p[4], inst_p[5], inst_p[6], inst_p[7], inst_p[16]
    car_load = st_p[1]
    n_f, t_d, t_a = flow_n[fid], flow_td[fid], flow_ta[fid]
    num_s = car_load.shape[0]

    found = False
    br1, bx1, br2, bx2 = -1, 0, -1, 0
    bmax = 9_000_000_000_000_000_000
    bkey = 1e30

    for idx in range(opt_off[fid], opt_off[fid + 1]):
        r1, r2 = opt_r1[idx], opt_r2[idx]
        m1 = r_car[r1]
        m2 = r_car[r2] if r2 >= 0 else -1
        if (m1 != target_m and m2 != target_m) or ban_mask[m1] or (r2 >= 0 and ban_mask[m2]):
            continue
        # Protège le seuil alpha*trans des anciennes compagnies (hors target_m)
        ok_old = True
        if old_m1 >= 0 and old_m1 != target_m and old_m1 != m1 and old_m1 != m2:
            for s in range(num_s):
                if 0 < car_load[s, old_m1] < c_min[old_m1]:
                    ok_old = False
                    break
        if ok_old and old_m2 >= 0 and old_m2 != old_m1 and old_m2 != target_m and old_m2 != m1 and old_m2 != m2:
            for s in range(num_s):
                if 0 < car_load[s, old_m2] < c_min[old_m2]:
                    ok_old = False
                    break
        if not ok_old:
            continue
        if r2 < 0:
            if not _eval_single_strict(r1, n_f, t_d, t_a, -1, -1, False, inst_p, st_p):
                continue
            x1c, x2c, r2c = n_f, 0, r1
        else:
            lo, hi = _eval_pair_strict_interval(
                r1, r2, n_f, t_d, t_a, -1, -1, False, inst_p, st_p
            )
            if lo > hi:
                continue
            x1c = hi if m1 == target_m else lo
            x2c, r2c = n_f - x1c, r2

        mc, _, wc = _score_candidate_jit(
            r1, x1c, r2c, x2c, n_f, t_d, t_a, 1.0, reuse_bonus, target_m,
            inst_p, st_p, scen_weights,
        )
        key = 0.65 * float(mc) + 0.35 * wc
        if (not found) or key < bkey:
            found, br1, bx1, br2, bx2, bmax, bkey = True, r1, x1c, r2c, x2c, mc, key
    return found, br1, bx1, br2, bx2, bmax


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


@njit(cache=True)
def _vnd_relocate_pass_jit(
    flow_order: np.ndarray, f_r1: np.ndarray, f_x1: np.ndarray,
    f_r2: np.ndarray, f_x2: np.ndarray, ban_mask: np.ndarray, check_min: bool,
    use_weighted: bool, reuse_bonus: float, inst_p: tuple, st_p: tuple,
    scen_weights: np.ndarray,
) -> tuple[int, int]:
    """Passe VND (N1+N2) : relocalise et optimise le split exact de chaque flux."""
    flow_n, flow_td, flow_ta, opt_off, r_car = inst_p[0], inst_p[1], inst_p[2], inst_p[4], inst_p[7]
    scen_vf, scen_reuse = st_p[6], st_p[7]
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
        cur_key = 0.65 * float(cur_max) + 0.35 * cur_w

        _apply_flow_jit(fid, cr1, cx1, cr2, cx2, -1, inst_p, st_p)
        if reuse_bonus > 0.0:
            cm_b, cs_b, cw_b = _score_candidate_jit(
                cr1, cx1, cr2, cx2, flow_n[fid], flow_td[fid], flow_ta[fid],
                1.0, reuse_bonus, -1, inst_p, st_p, scen_weights,
            )
            cur_max, cur_sum = cm_b, cs_b
            cur_key = 0.65 * float(cm_b) + 0.35 * cw_b

        evals += opt_off[fid + 1] - opt_off[fid]
        found, br1, bx1, br2, bx2, bmax, bsum, bkey, _ = _find_best_option_jit(
            fid, om1, om2, ban_mask, check_min, 1.0, reuse_bonus, -1,
            use_weighted, 0.0, rng_d, inst_p, st_p, scen_weights,
        )
        changed = found and (br1 != cr1 or bx1 != cx1 or br2 != cr2 or bx2 != cx2)
        accept = changed and (
            (bkey < cur_key - 1.0 and bmax <= cur_max + 200_000)
            if use_weighted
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
def _repair_subset_jit(
    destroyed: np.ndarray, mode: int, f_r1: np.ndarray, f_x1: np.ndarray,
    f_r2: np.ndarray, f_x2: np.ndarray, ban_mask: np.ndarray, check_min: bool,
    fixed_mult: float, reuse_bonus: float, prefer_m: int, use_weighted: bool,
    noise_scale: float, rng_state: np.ndarray, inst_p: tuple, st_p: tuple,
    scen_weights: np.ndarray,
) -> int:
    """Réinsère un sous-ensemble détruit : ``mode=0`` glouton, ``mode=1`` regret-2."""
    flow_n, flow_spot, opt_off = inst_p[0], inst_p[3], inst_p[4]
    q, evals = destroyed.shape[0], 0
    if mode == 0:
        for i in range(q):
            fid = destroyed[i]
            n_f = flow_n[fid]
            if n_f <= 0:
                continue
            evals += opt_off[fid + 1] - opt_off[fid]
            found, br1, bx1, br2, bx2, _, _, _, _ = _find_best_option_jit(
                fid, -1, -1, ban_mask, check_min, fixed_mult, reuse_bonus,
                prefer_m, use_weighted, noise_scale, rng_state, inst_p, st_p, scen_weights,
            )
            if not found:
                r_sp = flow_spot[fid]
                br1, bx1, br2, bx2 = r_sp, n_f, r_sp, 0
            f_r1[fid], f_x1[fid], f_r2[fid], f_x2[fid] = br1, bx1, br2, bx2
            _apply_flow_jit(fid, br1, bx1, br2, bx2, 1, inst_p, st_p)
    else:
        done = np.zeros(q, dtype=np.bool_)
        for _ in range(q):
            pick_i, pick_reg = -1, -1.0
            pr1, px1, pr2, px2 = -1, 0, -1, 0
            for i in range(q):
                if done[i]:
                    continue
                fid = destroyed[i]
                n_f = flow_n[fid]
                evals += opt_off[fid + 1] - opt_off[fid]
                found, br1, bx1, br2, bx2, _, _, k1, k2 = _find_best_option_jit(
                    fid, -1, -1, ban_mask, check_min, fixed_mult, reuse_bonus,
                    prefer_m, True, 0.0, rng_state, inst_p, st_p, scen_weights,
                )
                if not found:
                    r_sp = flow_spot[fid]
                    br1, bx1, br2, bx2, reg = r_sp, n_f, r_sp, 0, 1e18
                else:
                    reg = (k2 - k1) if k2 < 1e29 else 1e18
                if pick_i < 0 or reg > pick_reg:
                    pick_i, pick_reg, pr1, px1, pr2, px2 = i, reg, br1, bx1, br2, bx2
            done[pick_i] = True
            fid = destroyed[pick_i]
            f_r1[fid], f_x1[fid], f_r2[fid], f_x2[fid] = pr1, px1, pr2, px2
            _apply_flow_jit(fid, pr1, px1, pr2, px2, 1, inst_p, st_p)
    return evals


# =============================================================================
# Optimisation exacte de la réutilisation y (HiGHS LP + MILP ciblé)
# =============================================================================


def solve_exact_minmax_reuse(
    instance: Instance, f_r1: np.ndarray, f_x1: np.ndarray,
    f_r2: np.ndarray, f_x2: np.ndarray, scen_vf: np.ndarray,
    milp_time_limit: float = 0.0,
) -> tuple[int, np.ndarray, dict[tuple[int, int], int]]:
    """Résout ``min_y max_s (scen_vf[s] - save_s(y))`` via HiGHS LP (+ MILP optionnel)."""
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
        frac_mask = (y_lp - y_int) > 1e-4
        frac = np.flatnonzero(frac_mask)
        for _ in range(120):
            s_star = int(np.argmax(scen_vf - reuse_int))
            best_e, best_g = -1, 0
            # Priorité aux variables fractionnaires du PL, sinon toute arête active sur s*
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

    if milp_time_limit >= 0.05 and worst_int > z_lb + 200:
        # Filtrage des scénarios critiques (évite les timeouts HiGHS sur la matrice complète)
        integ = np.ones(n_e + 1, dtype=np.int8)
        integ[n_e] = 0
        gap_init = worst_int - z_lb
        tot_cur = scen_vf - reuse_int
        thresh = z_lb - max(250_000, 4 * gap_init)
        crit_set = set(int(s) for s in np.flatnonzero(tot_cur >= thresh))
        crit_set.update(int(s) for s in np.argsort(tot_cur)[-min(5, num_s) :])
        cap_rows = np.arange(num_s, n_rows, dtype=np.int64)
        mip_dl = time.perf_counter() + milp_time_limit

        for _ in range(2):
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


# =============================================================================
# Précalcul CSR des options par flux et moteur métaheuristique
# =============================================================================


def _build_flow_options(instance: Instance) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construit les tableaux CSR d'options valides (r1, r2) diversifiées par flux."""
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
        # Élimine les routes strictement dominées (même compagnie, mêmes ports, même profil de panne)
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
                    elif inv_c < 10:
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
            if len(pairs) <= 220:
                for _, _, ra, rb in pairs:
                    _add(ra, rb)
            else:
                pairs.sort(key=lambda x: x[0])
                for _, _, ra, rb in pairs[:75]:
                    _add(ra, rb)
                if has_rd or has_ra:
                    for _, _, ra, rb in sorted(pairs, key=lambda x: x[1])[:25]:
                        _add(ra, rb)
                cnt_mm: dict[tuple[int, int], int] = {}
                for _, _, ra, rb in pairs:
                    ma, mb = int(r_m[ra]), int(r_m[rb])
                    km = (ma, mb) if ma <= mb else (mb, ma)
                    if cnt_mm.get(km, 0) < 3:
                        cnt_mm[km] = cnt_mm.get(km, 0) + 1
                        _add(ra, rb)

        for a, b in opts:
            all_r1.append(a)
            all_r2.append(b)
        offsets[fid + 1] = len(all_r1)

    return offsets, np.ascontiguousarray(all_r1, dtype=np.int64), np.ascontiguousarray(all_r2, dtype=np.int64)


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


class _MetaEngine:
    """Moteur combinant multi-start, VND, consolidation (m,t), réveil compagnies et ALNS."""

    def __init__(self, inst: Instance, manager: SolutionManager[Instance, Solution], seed: int = 42) -> None:
        self.inst = inst
        self.manager = manager
        self.rng = np.random.default_rng(seed)
        self.jit_rng = np.array([max(1, seed * 2654435761 + 17)], dtype=np.int64)
        self.opt_off, self.opt_r1, self.opt_r2 = _build_flow_options(inst)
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
        self.no_ban = np.zeros(inst.num_carriers, dtype=np.bool_)

        spot_m = inst.spot_carrier_id
        self.flow_min_u = np.zeros(inst.num_flows, dtype=np.int64)
        self.flow_gain_pot = np.zeros(inst.num_flows, dtype=np.int64)
        self.site_total_vol = np.zeros(inst.num_sites, dtype=np.int64)
        c_sets: list[set[int]] = [set() for _ in range(inst.num_carriers)]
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
            if inst.site_reutil[td] > 0 or inst.site_reutil[ta] > 0:
                self.reutil_flows.append(f)
            for r in rs:
                m = int(inst.route_carrier[int(r)])
                if m != spot_m:
                    c_sets[m].add(f)
        self.carrier_flows = [np.ascontiguousarray(sorted(s), dtype=np.int64) for s in c_sets]
        self.all_flows = np.arange(inst.num_flows, dtype=np.int64)

        self.best_cost: float = float("inf")
        self.best_state: _SearchState | None = None
        self.total_evals: int = 0
        self.alns_iters: int = 0
        self.submits_accepted: int = 0

    def _weights(self, st: _SearchState, sharp: float = 0.012) -> np.ndarray:
        tot = st.scen_vf - st.scen_reuse
        wm = float(tot.max())
        ex = np.exp(np.clip((tot.astype(np.float64) - wm) / max(wm * sharp, 1.0), -40.0, 0.0)) + 1e-3
        return np.ascontiguousarray(ex / ex.sum(), dtype=np.float64)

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

    def _remove_flows(self, st: _SearchState, fids: np.ndarray | list[int]) -> None:
        for fid in fids:
            fi = int(fid)
            _apply_flow_jit(fi, int(st.f_r1[fi]), int(st.f_x1[fi]), int(st.f_r2[fi]), int(st.f_x2[fi]), -1, self.inst_p, st.pack)
            st.f_x1[fi] = 0
            st.f_x2[fi] = 0

    def _repair(
        self, st: _SearchState, destroyed: np.ndarray, mode: int, ban: np.ndarray,
        check_min: bool, fm: float, r_bon: float, weighted: bool, noise: float,
        w: np.ndarray, pref_m: int = -1,
    ) -> None:
        self.total_evals += _repair_subset_jit(
            destroyed, mode, st.f_r1, st.f_x1, st.f_r2, st.f_x2, ban, check_min,
            fm, r_bon, pref_m, weighted, noise, self.jit_rng, self.inst_p, st.pack, w,
        )

    def _state_from_sol(self, sol: Solution) -> _SearchState:
        inst = self.inst
        st = _SearchState(inst)
        x_nom = np.zeros(inst.num_routes, dtype=np.int64)
        for r, q in sol.x.items():
            x_nom[int(r)] = int(q)
        for f in range(inst.num_flows):
            rs = inst.flow_routes[f]
            xs = x_nom[rs]
            pos = np.flatnonzero(xs > 0)
            if pos.size >= 1:
                st.f_r1[f], st.f_x1[f], st.f_r2[f] = int(rs[pos[0]]), int(xs[pos[0]]), int(rs[pos[0]])
            if pos.size == 2:
                st.f_r2[f], st.f_x2[f] = int(rs[pos[1]]), int(xs[pos[1]])
        _rebuild_state_jit(st.f_r1, st.f_x1, st.f_r2, st.f_x2, self.inst_p, st.pack)
        self._update_reuse(st, rounds=6)
        return st

    def _submit_if_best(self, st: _SearchState, milp_tl: float = 0.0, force_y: bool = False) -> float:
        if not self._feasible(st):
            return float("inf")
        if (not force_y) and milp_tl <= 0.0 and self.best_cost < float("inf") and float(st.worst_cost) > self.best_cost + 2_500_000.0:
            return float(st.worst_cost)
        inst = self.inst
        w_ex, r_ex, y_map = solve_exact_minmax_reuse(inst, st.f_r1, st.f_x1, st.f_r2, st.f_x2, st.scen_vf, milp_time_limit=milp_tl)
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
        if float(w_ex) < self.best_cost - 1e-9:
            x_map: dict[int, int] = {}
            for f in range(inst.num_flows):
                if st.f_x1[f] > 0:
                    r1 = int(st.f_r1[f])
                    x_map[r1] = x_map.get(r1, 0) + int(st.f_x1[f])
                if st.f_x2[f] > 0:
                    r2 = int(st.f_r2[f])
                    x_map[r2] = x_map.get(r2, 0) + int(st.f_x2[f])
            acc, res = self.manager.submit(Solution(x=x_map, y=y_map), solver_name="meta_solver")
            if res.feasible and res.cost < self.best_cost - 1e-9:
                self.best_cost = res.cost
                self.best_state = st.clone()
                if acc:
                    self.submits_accepted += 1
        return float(w_ex)

    # -------------------------------------------------------------------------
    # Réparation des seuils alpha*trans(m) : boost Numba agressif puis drainage
    # -------------------------------------------------------------------------

    def _try_boost(self, st: _SearchState, m: int, sc_bad: np.ndarray, ban: np.ndarray) -> bool:
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        min_req = int(inst.carrier_min_trans_int[m])
        moved = False
        # 1) Étend d'abord le split des flux utilisant déjà m sans ouvrir de nouveaux sites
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

        # 2) Migre des flux éligibles (priorité aux flux SPOT) sur m
        cands = [
            (
                int(inst.flow_n[int(f)])
                * (3 if (int(inst.route_carrier[st.f_r1[int(f)]]) == spot_m or (st.f_x2[int(f)] > 0 and int(inst.route_carrier[st.f_r2[int(f)]]) == spot_m)) else 1),
                int(f),
            )
            for f in self.carrier_flows[m]
            if not (
                (st.f_x1[int(f)] > 0 and int(inst.route_carrier[st.f_r1[int(f)]]) == m)
                or (st.f_x2[int(f)] > 0 and int(inst.route_carrier[st.f_r2[int(f)]]) == m)
            )
        ]
        cands.sort(reverse=True)
        w = self._weights(st)
        for _, fid in cands[:90]:
            if np.all(st.carrier_load[sc_bad, m] >= min_req):
                return True
            still = np.ascontiguousarray(sc_bad[st.carrier_load[sc_bad, m] < min_req], dtype=np.int64)
            cr1, cx1, cr2, cx2 = int(st.f_r1[fid]), int(st.f_x1[fid]), int(st.f_r2[fid]), int(st.f_x2[fid])
            _apply_flow_jit(fid, cr1, cx1, cr2, cx2, -1, self.inst_p, st.pack)
            ok, br1, bx1, br2, bx2 = _find_best_boost_jit(fid, m, still, min_req, ban, self.inst_p, st.pack, w)
            if ok:
                st.f_r1[fid], st.f_x1[fid], st.f_r2[fid], st.f_x2[fid] = br1, bx1, br2, bx2
                _apply_flow_jit(fid, br1, bx1, br2, bx2, 1, self.inst_p, st.pack)
                moved = True
            else:
                _apply_flow_jit(fid, cr1, cx1, cr2, cx2, 1, self.inst_p, st.pack)
        return moved and bool(np.all(st.carrier_load[sc_bad, m] >= min_req))

    def _repair_min_trans(
        self, st: _SearchState, ban: np.ndarray, fm: float = 1.0, protect_m: int = -1,
    ) -> bool:
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        lban = ban.copy()
        for att in range(24):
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
                # Tente d'abord le boost (seuil abaissé pour la compagnie en cours de réveil)
                if m == protect_m or int(st.carrier_load[:, m].max()) >= int(0.35 * min_req):
                    if self._try_boost(st, m, sc_bad, lban):
                        prog = True
                        break
                fids_bad = [
                    f for f in range(inst.num_flows)
                    if (st.f_x1[f] > 0 and int(inst.route_carrier[st.f_r1[f]]) == m and np.any(~inst.scenario_disabled[sc_bad, st.f_r1[f]]))
                    or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == m and np.any(~inst.scenario_disabled[sc_bad, st.f_r2[f]]))
                ]
                if fids_bad and len(fids_bad) <= 20 and att < 10:
                    tban = lban.copy()
                    tban[m] = True
                    self._remove_flows(st, fids_bad)
                    arr = np.array(sorted(fids_bad, key=lambda f: -int(inst.flow_n[f])), dtype=np.int64)
                    self._repair(st, arr, 0, tban, False, fm, 0.5, True, 0.0, self._weights(st))
                    prog = True
                    break
                lban[m] = True
                fids_m = [
                    f for f in range(inst.num_flows)
                    if (st.f_x1[f] > 0 and int(inst.route_carrier[st.f_r1[f]]) == m)
                    or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == m)
                ]
                self._remove_flows(st, fids_m)
                arr = np.array(sorted(fids_m, key=lambda f: -int(inst.flow_n[f])), dtype=np.int64)
                self._repair(st, arr, 0, lban, False, fm, 0.5, True, 0.0, self._weights(st))
                prog = True
                break
            if not prog:
                break
        return self._feasible(st)

    def _construct(
        self, order: np.ndarray, fm: float = 1.0, r_bon: float = 0.7, noise: float = 0.0,
        ban: np.ndarray | None = None, head_fm: float | None = None, head_n: int = 75,
        pref_m: int = -1,
    ) -> _SearchState | None:
        inst = self.inst
        st = _SearchState(inst)
        bmask = self.no_ban if ban is None else ban
        w = np.full(inst.num_scenarios, 1.0 / inst.num_scenarios, dtype=np.float64)
        for start in range(0, order.shape[0], 35):
            chunk = order[start : start + 35]
            if start > 0:
                w = self._weights(st, sharp=0.022)
            cur_fm = head_fm if (head_fm is not None and start < head_n) else fm
            cur_pm = pref_m if start < 45 else -1
            self._repair(st, chunk, 0, bmask, False, cur_fm, r_bon, True, noise, w, pref_m=cur_pm)
        if not self._repair_min_trans(st, bmask, fm=fm):
            return None
        self._update_reuse(st, rounds=5)
        return st

    # -------------------------------------------------------------------------
    # Voisinages VND : N2 reloc/split, N3 (m,t) & slots, réveil compagnies, swaps, N1 y-split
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
                c = u1 * x1 if x2 <= 0 else (u2 * nf if inst.scenario_disabled[sc, r1] else (u1 * nf if inst.scenario_disabled[sc, r2] else u1 * x1 + u2 * x2))
                es += max(0, c - base)
            exc[f] = es
        return np.ascontiguousarray(np.argsort(-exc), dtype=np.int64)

    def _vnd_n1_reuse_splits(self, st: _SearchState, deadline: float) -> bool:
        """Ajuste finement (x1, n_f - x1) sur sites de réutilisation (polissage final)."""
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

    def _vnd_n3_mt(self, st: _SearchState, deadline: float, max_trials: int = 50) -> bool:
        """Ferme un couple (m, t) peu rentable ou libère un slot pour un gros flux SPOT."""
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        mt_f: dict[tuple[int, int], list[int]] = {}
        mt_v: dict[tuple[int, int], int] = {}
        for f in range(inst.num_flows):
            nf, td, ta = int(inst.flow_n[f]), int(inst.flow_t_dep[f]), int(inst.flow_t_arr[f])
            ms = {
                int(inst.route_carrier[r])
                for r, x in ((int(st.f_r1[f]), int(st.f_x1[f])), (int(st.f_r2[f]), int(st.f_x2[f])))
                if x > 0 and int(inst.route_carrier[r]) != spot_m
            }
            for m in ms:
                for t in (td, ta) if ta != td else (td,):
                    mt_f.setdefault((m, t), []).append(f)
                    mt_v[(m, t)] = mt_v.get((m, t), 0) + nf

        active = sorted(
            [(float(mt_v[k]) / max(float(inst.carrier_fixed_cost[k[0]]), 1.0), k[0], k[1], fs) for k, fs in mt_f.items() if len(fs) <= 28],
            key=lambda x: x[0],
        )
        max_rcap = int(st.scen_reuse.max()) + 1_200_000
        for trials, (_, m, t, fids) in enumerate(active):
            if time.perf_counter() >= deadline or trials >= max_trials:
                break
            cand = st.clone()
            self._remove_flows(cand, fids)
            tban = self.no_ban.copy()
            tban[m] = True
            arr = np.array(sorted(fids, key=lambda f: -int(inst.flow_n[f])), dtype=np.int64)
            w = self._weights(cand)
            self._repair(cand, arr, 0, tban, False, 1.0, 0.4, False, 0.0, w)
            if int(st.sites_used[:, m].max()) >= int(inst.carrier_max_sites[m]):
                benef = [
                    int(f) for f in self.carrier_flows[m]
                    if int(inst.flow_t_dep[f]) != t and int(inst.flow_t_arr[f]) != t
                    and (int(inst.route_carrier[cand.f_r1[f]]) == spot_m or (cand.f_x2[f] > 0 and int(inst.route_carrier[cand.f_r2[f]]) == spot_m))
                ]
                if benef:
                    benef.sort(key=lambda f: -int(inst.flow_n[f]))
                    _, ev = _vnd_relocate_pass_jit(
                        np.array(benef[:25], dtype=np.int64), cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2,
                        self.no_ban, False, False, 0.0, self.inst_p, cand.pack, w,
                    )
                    self.total_evals += ev
            if int(cand.scen_vf.max()) - max_rcap > st.worst_cost:
                continue
            if not self._feasible(cand) and not self._repair_min_trans(cand, self.no_ban):
                continue
            self._update_reuse(cand, rounds=4)
            if cand.worst_cost < st.worst_cost or (cand.worst_cost == st.worst_cost and cand.sum_cost < st.sum_cost):
                st.copy_from(cand)
                return True
        return False

    def _select_wake_cluster(self, st: _SearchState, m: int, mode: int = 0) -> tuple[set[int], list[tuple[int, int]]]:
        """Sélectionne <= max_sites[m] sites maximisant (économie_totale - coût_fixe) pour m."""
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        max_s, fc_m = int(inst.carrier_max_sites[m]), int(inst.carrier_fixed_cost[m])
        min_req = int(inst.carrier_min_trans_int[m])
        top_sc = np.argsort(st.scen_vf - st.scen_reuse)[-3:]

        # Évalue l'économie potentielle de chaque flux éligible à m sur les scénarios critiques
        edges: list[tuple[int, int, int, int, int]] = []  # (fid, td, ta, vol, score)
        for f in self.carrier_flows[m]:
            fi, nf = int(f), int(inst.flow_n[int(f)])
            r1, x1, r2, x2 = int(st.f_r1[fi]), int(st.f_x1[fi]), int(st.f_r2[fi]), int(st.f_x2[fi])
            u1, u2 = int(inst.route_unit_cost[r1]), int(inst.route_unit_cost[r2])
            cur_c = 0
            for sc in top_sc:
                cur_c += u1 * x1 if x2 <= 0 else (
                    u2 * nf if inst.scenario_disabled[sc, r1]
                    else (u1 * nf if inst.scenario_disabled[sc, r2] else u1 * x1 + u2 * x2)
                )
            cur_avg = cur_c // len(top_sc)
            best_m_u = min(int(inst.route_unit_cost[r]) for r in inst.flow_routes[fi] if int(inst.route_carrier[r]) == m)
            sav = max(0, cur_avg - best_m_u * nf)
            uses_sp = int(inst.route_carrier[r1]) == spot_m or (x2 > 0 and int(inst.route_carrier[r2]) == spot_m)
            if mode == 2:
                # Ciblage pur des flux SPOT (priorité maximale sur strikes)
                sc_val = (sav * 2 + 400 * nf) if uses_sp else (sav // 2)
            else:
                sc_val = int(sav * (1.8 if uses_sp else 1.0)) + (350 * nf if mode == 1 else (250 * nf if uses_sp else 0))
            if sc_val > 0:
                edges.append((fi, int(inst.flow_t_dep[fi]), int(inst.flow_t_arr[fi]), nf, sc_val))
        if not edges:
            return set(), []

        if mode in (0, 2):
            # Épluchage glouton (Densest k-Subgraph) : élimine les sites non rentables (< fc_m)
            active_t = {t for _, td, ta, _, _ in edges for t in (td, ta)}
            while len(active_t) > 3:
                t_sc: dict[int, int] = {t: 0 for t in active_t}
                t_vol: dict[int, int] = {t: 0 for t in active_t}
                tot_v = 0
                for _, td, ta, nf, sv in edges:
                    if td in active_t and ta in active_t:
                        tot_v += nf
                        t_sc[td] += sv
                        t_vol[td] += nf
                        if ta != td:
                            t_sc[ta] += sv
                            t_vol[ta] += nf
                worst_t = min(active_t, key=lambda t: t_sc[t])
                if len(active_t) <= max_s and (t_sc[worst_t] >= fc_m or tot_v - t_vol[worst_t] < int(1.55 * min_req)):
                    break
                active_t.remove(worst_t)
            site_set = active_t
        else:
            # Expansion gloutonne depuis le meilleur flux en maximisant (économie - coût_fixe)
            best_e = max(edges, key=lambda e: e[4])
            site_set = {best_e[1], best_e[2]}
            cand_t = {t for _, td, ta, _, _ in edges for t in (td, ta)} - site_set
            cur_vol = sum(nf for _, td, ta, nf, _ in edges if td in site_set and ta in site_set)
            while len(site_set) < max_s and cand_t:
                best_t, best_gain, best_dv = -1, -10**18, 0
                for t in cand_t:
                    g, dv = 0, 0
                    for _, td, ta, nf, sv in edges:
                        if (td == t and (ta in site_set or ta == t)) or (ta == t and td in site_set):
                            g += sv
                            dv += nf
                    net = g - fc_m
                    if net > best_gain:
                        best_t, best_gain, best_dv = t, net, dv
                if best_t < 0 or (best_gain <= 0 and cur_vol >= int(1.45 * min_req)):
                    break
                site_set.add(best_t)
                cand_t.remove(best_t)
                cur_vol += best_dv

        ranked = sorted(
            [(sv, fi) for fi, td, ta, _, sv in edges if td in site_set and ta in site_set],
            reverse=True,
        )
        return site_set, ranked

    def _wake_carrier_cluster(
        self, st: _SearchState, m: int, deadline: float, mode: int = 0,
    ) -> _SearchState | None:
        """Réveille en bloc la compagnie dormante ``m`` sans réveiller d'autres dormantes."""
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        site_set, ranked = self._select_wake_cluster(st, m, mode=mode)
        if len(ranked) < 3 or not site_set:
            return None
        min_req = int(inst.carrier_min_trans_int[m])
        cand = st.clone()
        # Interdit les AUTRES compagnies dormantes (évite d'ouvrir un secours à 1 TEU < c_min)
        wake_ban = self.no_ban.copy()
        for om in range(inst.num_carriers):
            if om != spot_m and om != m and int(st.carrier_load[:, om].max()) == 0:
                wake_ban[om] = True
        w = self._weights(cand, sharp=0.015)

        # Phase 1 : bascule sélective des flux SPOT/rentables du cluster (sans explosion pire-cas)
        placed = 0
        for _, fid in ranked:
            cr1, cx1, cr2, cx2 = int(cand.f_r1[fid]), int(cand.f_x1[fid]), int(cand.f_r2[fid]), int(cand.f_x2[fid])
            om1 = int(inst.route_carrier[cr1]) if cx1 > 0 else -1
            om2 = int(inst.route_carrier[cr2]) if cx2 > 0 else -1
            cur_max = int((cand.scen_vf - cand.scen_reuse).max())
            _apply_flow_jit(fid, cr1, cx1, cr2, cx2, -1, self.inst_p, cand.pack)
            ok, br1, bx1, br2, bx2, bmax = _find_best_wake_option_jit(
                fid, m, om1, om2, wake_ban, 0.45, self.inst_p, cand.pack, w
            )
            # Accepte si gain variable/secours, ou marge modérée tant que m n'a pas passé min_req
            need_vol = int(cand.carrier_load[:, m].min()) < min_req
            tol = 1_200_000 if need_vol else 200_000
            if ok and bmax <= cur_max + tol:
                cand.f_r1[fid], cand.f_x1[fid], cand.f_r2[fid], cand.f_x2[fid] = br1, bx1, br2, bx2
                _apply_flow_jit(fid, br1, bx1, br2, bx2, 1, self.inst_p, cand.pack)
                placed += 1
            else:
                _apply_flow_jit(fid, cr1, cx1, cr2, cx2, 1, self.inst_p, cand.pack)

        # Phase 2 : complète avec d'autres flux du cluster si m est encore sous alpha*trans
        if int(cand.carrier_load[:, m].max()) == 0 or int(cand.carrier_load[:, m].min()) < min_req:
            in_ranked = {fi for _, fi in ranked}
            extras = sorted(
                [
                    (int(inst.flow_n[int(f)]), int(f))
                    for f in self.carrier_flows[m]
                    if int(f) not in in_ranked
                    and int(inst.flow_t_dep[int(f)]) in site_set
                    and int(inst.flow_t_arr[int(f)]) in site_set
                ],
                reverse=True,
            )
            for _, fid in extras:
                if int(cand.carrier_load[:, m].min()) >= min_req:
                    break
                cr1, cx1, cr2, cx2 = int(cand.f_r1[fid]), int(cand.f_x1[fid]), int(cand.f_r2[fid]), int(cand.f_x2[fid])
                om1 = int(inst.route_carrier[cr1]) if cx1 > 0 else -1
                om2 = int(inst.route_carrier[cr2]) if cx2 > 0 else -1
                _apply_flow_jit(fid, cr1, cx1, cr2, cx2, -1, self.inst_p, cand.pack)
                ok, br1, bx1, br2, bx2, _ = _find_best_wake_option_jit(
                    fid, m, om1, om2, wake_ban, 0.35, self.inst_p, cand.pack, w
                )
                if ok:
                    cand.f_r1[fid], cand.f_x1[fid], cand.f_r2[fid], cand.f_x2[fid] = br1, bx1, br2, bx2
                    _apply_flow_jit(fid, br1, bx1, br2, bx2, 1, self.inst_p, cand.pack)
                else:
                    _apply_flow_jit(fid, cr1, cx1, cr2, cx2, 1, self.inst_p, cand.pack)

        if int(cand.carrier_load[:, m].max()) == 0:
            return None
        if not self._repair_min_trans(cand, wake_ban, fm=1.0, protect_m=m):
            return None
        if int(cand.carrier_load[:, m].max()) == 0:
            return None

        # Phase 3 : exploitation globale des nouveaux slots de m + nettoyage des sites redondants
        for use_w, rb in ((True, 0.45), (False, 0.0)):
            w_r = self._weights(cand, sharp=0.01)
            _, ev = _vnd_relocate_pass_jit(
                self._crit_order(cand), cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2,
                wake_ban, True, use_w, rb, self.inst_p, cand.pack, w_r,
            )
            self.total_evals += ev
        self._update_reuse(cand, rounds=5)
        if time.perf_counter() < deadline:
            if self._vnd_n3_mt(cand, min(deadline, time.perf_counter() + 0.45), max_trials=24):
                _, ev = _vnd_relocate_pass_jit(
                    self._crit_order(cand), cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2,
                    wake_ban, True, False, 0.0, self.inst_p, cand.pack, self._weights(cand, sharp=0.01),
                )
                self.total_evals += ev
                self._update_reuse(cand, rounds=5)
        return cand

    def _vnd_wake_and_slot_swap(self, st: _SearchState, deadline: float) -> bool:
        """Réveille en bloc une compagnie dormante ou échange 2 slots bas-volume."""
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        inactive = sorted(
            [m for m in range(inst.num_carriers) if m != spot_m and st.carrier_load[:, m].max() == 0],
            key=lambda m: -int(inst.carrier_trans[m]),
        )
        for m in inactive:
            for mode in (2, 0, 1):
                if time.perf_counter() >= deadline:
                    break
                cand = self._wake_carrier_cluster(st, m, deadline, mode=mode)
                if cand is None:
                    continue
                # Si le réveil est prometteur, laisse une courte passe de consolidation avant de juger
                if st.worst_cost <= cand.worst_cost < st.worst_cost + 1_800_000 and time.perf_counter() < deadline:
                    self._vnd_n3_mt(cand, min(deadline, time.perf_counter() + 0.40), max_trials=24)
                    self._vnd_close_or_prune_carrier(cand, min(deadline, time.perf_counter() + 0.45), max_c=2)
                if cand.worst_cost < st.worst_cost + 350_000:
                    w_ex, r_ex, _ = solve_exact_minmax_reuse(
                        inst, cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2, cand.scen_vf, milp_time_limit=0.0
                    )
                    if w_ex < cand.worst_cost:
                        cand.scen_reuse[:], cand.worst_cost = r_ex, int(w_ex)
                        cand.sum_cost = int((cand.scen_vf - r_ex).sum())
                if cand.worst_cost < st.worst_cost:
                    st.copy_from(cand)
                    return True

        # Swap de 2 sites bas-volume contre gros flux SPOT sur compagnies saturées
        for m in range(inst.num_carriers):
            if m == spot_m or time.perf_counter() >= deadline or int(st.sites_used[:, m].max()) < int(inst.carrier_max_sites[m]):
                continue
            t_v: dict[int, int] = {}
            t_f: dict[int, list[int]] = {}
            for f in range(inst.num_flows):
                if (st.f_x1[f] > 0 and int(inst.route_carrier[st.f_r1[f]]) == m) or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == m):
                    td, ta = int(inst.flow_t_dep[f]), int(inst.flow_t_arr[f])
                    for t in (td, ta) if ta != td else (td,):
                        t_v[t] = t_v.get(t, 0) + int(inst.flow_n[f])
                        t_f.setdefault(t, []).append(f)
            low_ts = sorted(t_v.items(), key=lambda kv: kv[1])[:2]
            if len(low_ts) < 2:
                continue
            sp_big = sorted(
                [
                    int(f) for f in self.carrier_flows[m]
                    if int(inst.flow_n[f]) >= 80 and (
                        int(inst.route_carrier[st.f_r1[f]]) == spot_m
                        or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == spot_m)
                    )
                ],
                key=lambda f: -int(inst.flow_n[f]),
            )[:20]
            drop = list(set(t_f[low_ts[0][0]] + t_f[low_ts[1][0]]))
            if not sp_big or len(drop) > 16:
                continue
            sub = sp_big + [f for f in drop if f not in set(sp_big)]
            cand = st.clone()
            self._remove_flows(cand, sub)
            self._repair(cand, np.array(sub, dtype=np.int64), 0, self.no_ban, False, 1.0, 0.4, False, 0.0, self._weights(cand))
            if not self._feasible(cand) and not self._repair_min_trans(cand, self.no_ban):
                continue
            self._update_reuse(cand, rounds=4)
            if cand.worst_cost < st.worst_cost:
                st.copy_from(cand)
                return True
        return False

    def _low_vol_slots(self, st: _SearchState, exclude_m: int, max_slots: int = 2) -> list[int]:
        """Identifie les flux de 1-2 couples (m', t') peu chargés sur d'autres compagnies saturées."""
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        mt_f: dict[tuple[int, int], list[int]] = {}
        mt_v: dict[tuple[int, int], int] = {}
        for f in range(inst.num_flows):
            nf, td, ta = int(inst.flow_n[f]), int(inst.flow_t_dep[f]), int(inst.flow_t_arr[f])
            for r, x in ((int(st.f_r1[f]), int(st.f_x1[f])), (int(st.f_r2[f]), int(st.f_x2[f]))):
                m = int(inst.route_carrier[r])
                if x > 0 and m != spot_m and m != exclude_m and int(st.sites_used[:, m].max()) >= int(inst.carrier_max_sites[m]):
                    for t in (td, ta) if ta != td else (td,):
                        mt_f.setdefault((m, t), []).append(f)
                        mt_v[(m, t)] = mt_v.get((m, t), 0) + nf
        cands = sorted([(v, fs) for k, fs in mt_f.items() for v in (mt_v[k],) if len(fs) <= 10], key=lambda x: x[0])
        out: list[int] = []
        seen: set[int] = set()
        for _, fs in cands[:max_slots]:
            for f in fs:
                if f not in seen:
                    seen.add(f)
                    out.append(f)
        return out

    def _vnd_close_or_prune_carrier(self, st: _SearchState, deadline: float, max_c: int = 5) -> bool:
        """Ferme ou élague (<= k sites) les compagnies au pire ratio coût_fixe / volume."""
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        ranked_m: list[tuple[float, int]] = []
        for m in range(inst.num_carriers):
            if m == spot_m:
                continue
            vol = int(st.carrier_load[:, m].max())
            ns = int(st.sites_used[:, m].max())
            if vol > 0 and ns > 0:
                ranked_m.append((float(ns * int(inst.carrier_fixed_cost[m])) / float(vol), m))
        ranked_m.sort(reverse=True)

        for _, m in ranked_m[:max_c]:
            if time.perf_counter() >= deadline:
                break
            fids_m = [
                f for f in range(inst.num_flows)
                if (st.f_x1[f] > 0 and int(inst.route_carrier[st.f_r1[f]]) == m)
                or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == m)
            ]
            if not fids_m:
                continue

            # A) Fermeture complète de m (directe puis avec libération de slots sur compagnies saturées)
            if len(fids_m) <= 95:
                tban = self.no_ban.copy()
                tban[m] = True
                for with_slots in (False, True):
                    if time.perf_counter() >= deadline:
                        break
                    extra = self._low_vol_slots(st, exclude_m=m, max_slots=2) if with_slots else []
                    if with_slots and not extra:
                        continue
                    sub = sorted(set(fids_m) | set(extra), key=lambda f: -int(self.flow_gain_pot[f]))
                    cand = st.clone()
                    self._remove_flows(cand, sub)
                    arr = np.array(sub, dtype=np.int64)
                    mode_rep = 1 if len(sub) <= 30 else 0
                    self._repair(cand, arr, mode_rep, tban, False, 1.0, 0.55, True, 0.0, self._weights(cand))
                    if not self._repair_min_trans(cand, tban, fm=1.0):
                        continue
                    _, ev = _vnd_relocate_pass_jit(
                        self._crit_order(cand), cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2,
                        tban, True, False, 0.0, self.inst_p, cand.pack, self._weights(cand, sharp=0.01),
                    )
                    self.total_evals += ev
                    self._update_reuse(cand, rounds=5)
                    if cand.worst_cost < st.worst_cost or (cand.worst_cost == st.worst_cost and cand.sum_cost < st.sum_cost):
                        st.copy_from(cand)
                        return True

            # B) Élagage de m aux top-k sites à plus fort volume
            t_vol: dict[int, int] = {}
            for f in fids_m:
                nf, td, ta = int(inst.flow_n[f]), int(inst.flow_t_dep[f]), int(inst.flow_t_arr[f])
                t_vol[td] = t_vol.get(td, 0) + nf
                if ta != td:
                    t_vol[ta] = t_vol.get(ta, 0) + nf
            ns = len(t_vol)
            if ns >= 4:
                ord_t = [t for t, _ in sorted(t_vol.items(), key=lambda kv: -kv[1])]
                for k in sorted({max(2, ns // 3), max(3, (2 * ns) // 3)}):
                    if k >= ns or time.perf_counter() >= deadline:
                        continue
                    keep = set(ord_t[:k])
                    drop_f = [f for f in fids_m if int(inst.flow_t_dep[f]) not in keep or int(inst.flow_t_arr[f]) not in keep]
                    if not drop_f or len(drop_f) >= len(fids_m):
                        continue
                    cand = st.clone()
                    self._remove_flows(cand, drop_f)
                    tban = self.no_ban.copy()
                    tban[m] = True
                    arr = np.array(sorted(drop_f, key=lambda f: -int(self.flow_gain_pot[f])), dtype=np.int64)
                    self._repair(cand, arr, 0, tban, False, 1.15, 0.5, True, 0.0, self._weights(cand))
                    if not self._feasible(cand) and not self._repair_min_trans(cand, self.no_ban, fm=1.0):
                        continue
                    self._update_reuse(cand, rounds=5)
                    if cand.worst_cost < st.worst_cost or (cand.worst_cost == st.worst_cost and cand.sum_cost < st.sum_cost):
                        st.copy_from(cand)
                        return True
        return False

    def _vnd_swap_pairs(self, st: _SearchState, deadline: float, max_pairs: int = 24) -> bool:
        """Débloque ports/compagnies saturés par échange conjoint de 2 flux."""
        inst, spot_m = self.inst, self.inst.spot_carrier_id
        targets = [int(f) for f in self._crit_order(st)[:22] if int(inst.flow_n[f]) >= 40]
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
        w, trials = self._weights(st), 0
        for fa in targets:
            if time.perf_counter() >= deadline or trials >= max_pairs:
                break
            rs_a = inst.flow_routes[fa][:5]
            pa = set(int(inst.route_p_dep[r]) for r in rs_a) | set(int(inst.route_p_arr[r]) for r in rs_a)
            ca = set(int(inst.route_carrier[r]) for r in rs_a) - {spot_m}
            parts = [
                fb for fb in occ
                if fb != fa and (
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
                self._repair(cand, np.array([fa, fb], dtype=np.int64), 0, self.no_ban, False, 1.0, 0.0, False, 0.0, w)
                if not self._feasible(cand):
                    continue
                self._update_reuse(cand, rounds=3)
                if cand.worst_cost < st.worst_cost:
                    st.copy_from(cand)
                    return True
        return False

    def _run_vnd(self, st: _SearchState, deadline: float, full: bool = True) -> _SearchState:
        for _ in range(12 if full else 4):
            if time.perf_counter() >= deadline:
                break
            pw, ps = st.worst_cost, st.sum_cost
            order, w = self._crit_order(st), self._weights(st, sharp=0.01)
            for use_w, r_bon in ((True, 0.55), (False, 0.0)):
                if time.perf_counter() >= deadline:
                    break
                bk = st.clone()
                mv, ev = _vnd_relocate_pass_jit(
                    order, st.f_r1, st.f_x1, st.f_r2, st.f_x2, self.no_ban,
                    True, use_w, r_bon, self.inst_p, st.pack, w,
                )
                self.total_evals += ev
                if mv > 0:
                    self._update_reuse(st, rounds=5)
                    if st.worst_cost > bk.worst_cost or (st.worst_cost == bk.worst_cost and st.sum_cost > bk.sum_cost):
                        st = bk
                    else:
                        w = self._weights(st, sharp=0.01)
            if st.worst_cost < pw:
                continue
            if time.perf_counter() < deadline and self._vnd_n3_mt(st, deadline, max_trials=50 if full else 14):
                continue
            if full and time.perf_counter() < deadline and self._vnd_wake_and_slot_swap(st, deadline):
                continue
            if full and time.perf_counter() < deadline and self._vnd_close_or_prune_carrier(st, deadline, max_c=5):
                continue
            if full and time.perf_counter() < deadline and self._vnd_swap_pairs(st, deadline, max_pairs=24):
                continue
            if st.worst_cost >= pw and st.sum_cost >= ps:
                break
        return st

    # -------------------------------------------------------------------------
    # 8 Opérateurs de destruction ALNS ciblés
    # -------------------------------------------------------------------------

    def _select_destroy(self, st: _SearchState, op: int) -> tuple[np.ndarray, np.ndarray, float, float, int]:
        inst, spot_m, nf = self.inst, self.inst.spot_carrier_id, self.inst.num_flows
        q = int(self.rng.integers(12, 36))
        ban, fm, r_bon, pref_m = self.no_ban.copy(), 1.0, 0.5, -1

        if op == 0:
            order = self._crit_order(st)
            pool = order[: min(nf, q * 2 + 10)]
            p = np.linspace(2.5, 0.5, len(pool))
            chosen = self.rng.choice(pool, size=min(q, len(pool)), replace=False, p=p / p.sum())
        elif op == 1:
            # Flux ayant basculé (reroutés) dans le scénario pire-cas s*
            s_star = int(np.argmax(st.scen_vf - st.scen_reuse))
            rer: list[tuple[int, int]] = []
            for f in range(nf):
                if st.f_x2[f] > 0 and (inst.scenario_disabled[s_star, st.f_r1[f]] or inst.scenario_disabled[s_star, st.f_r2[f]]):
                    surv = int(st.f_r2[f] if inst.scenario_disabled[s_star, st.f_r1[f]] else st.f_r1[f])
                    rer.append((int(inst.flow_n[f]) * max(1, int(inst.route_unit_cost[surv]) - int(self.flow_min_u[f])), f))
                elif st.f_x2[f] <= 0 and int(inst.route_carrier[st.f_r1[f]]) == spot_m:
                    rer.append((int(self.flow_gain_pot[f]), f))
            rer.sort(reverse=True)
            cset = {f for _, f in rer[: max(8, q // 2)]}
            ext = self._crit_order(st)[:40].tolist()
            self.rng.shuffle(ext)
            for f in ext:
                if len(cset) >= q:
                    break
                cset.add(f)
            chosen = np.array(list(cset), dtype=np.int64)
        elif op == 2:
            # Ferme 1-2 couples (m, t) + libère pour flux SPOT
            reg = [m for m in range(inst.num_carriers) if m != spot_m and st.carrier_load[:, m].max() > 0]
            cset = set()
            if reg:
                mp = int(self.rng.choice(reg))
                ats = np.flatnonzero(st.site_refs[:, mp, :].max(axis=0) > 0)
                if ats.size > 0:
                    tsp = set(int(t) for t in self.rng.choice(ats, size=min(int(self.rng.integers(1, 3)), ats.size), replace=False))
                    for f in range(nf):
                        um = (st.f_x1[f] > 0 and int(inst.route_carrier[st.f_r1[f]]) == mp) or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == mp)
                        if um and (int(inst.flow_t_dep[f]) in tsp or int(inst.flow_t_arr[f]) in tsp):
                            cset.add(f)
                    spf = [f for f in range(nf) if int(inst.route_carrier[st.f_r1[f]]) == spot_m or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == spot_m)]
                    self.rng.shuffle(spf)
                    cset.update(spf[: max(10, q - len(cset))])
            if len(cset) < 6:
                cset.update(int(x) for x in self.rng.choice(nf, size=q, replace=False))
            chosen = np.array(list(cset)[:45], dtype=np.int64)
            fm = float(self.rng.choice([1.0, 1.4, 2.0]))
        elif op == 3:
            # Goulot port saturé
            prat = st.port_load.max(axis=0) / np.maximum(inst.port_manut, 1)
            prat[inst.spot_port_id] = 0.0
            pp = int(self.rng.choice(np.argsort(-prat)[:6]))
            fids = [
                f for f in range(nf)
                if int(inst.route_p_dep[st.f_r1[f]]) == pp or int(inst.route_p_arr[st.f_r1[f]]) == pp
                or (st.f_x2[f] > 0 and (int(inst.route_p_dep[st.f_r2[f]]) == pp or int(inst.route_p_arr[st.f_r2[f]]) == pp))
            ]
            pool = list(set(fids + self._crit_order(st)[:25].tolist()))
            self.rng.shuffle(pool)
            chosen = np.array(pool[: min(q, len(pool))], dtype=np.int64)
        elif op == 4 and self.reutil_sites.size > 0:
            # Cluster sur site de réutilisation
            tp = int(self.rng.choice(self.reutil_sites))
            fids = [f for f in range(nf) if int(inst.flow_t_dep[f]) == tp or int(inst.flow_t_arr[f]) == tp]
            self.rng.shuffle(fids)
            chosen, r_bon = np.array(fids[: min(38, max(q, len(fids)))], dtype=np.int64), 0.95
        elif op == 5:
            # Réveil massif dormante (géré en bloc dans run) ou élagage de sites d'une active peu dense
            inact = [m for m in range(inst.num_carriers) if m != spot_m and st.carrier_load[:, m].max() == 0]
            if inact:
                pref_m = int(self.rng.choice(inact))
                return np.empty(0, dtype=np.int64), ban, fm, r_bon, pref_m
            act = [
                (float(int(st.sites_used[:, m].max()) * int(inst.carrier_fixed_cost[m])) / max(float(st.carrier_load[:, m].max()), 1.0), m)
                for m in range(inst.num_carriers) if m != spot_m and st.carrier_load[:, m].max() > 0 and st.sites_used[:, m].max() >= 4
            ]
            if act:
                wts = np.array([max(r, 1.0) ** 2 for r, _ in act], dtype=np.float64)
                mc = act[int(self.rng.choice(len(act), p=wts / wts.sum()))][1]
                fids_m = [f for f in range(nf) if (st.f_x1[f] > 0 and int(inst.route_carrier[st.f_r1[f]]) == mc) or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == mc)]
                t_vol: dict[int, int] = {}
                for f in fids_m:
                    t_vol[int(inst.flow_t_dep[f])] = t_vol.get(int(inst.flow_t_dep[f]), 0) + int(inst.flow_n[f])
                    t_vol[int(inst.flow_t_arr[f])] = t_vol.get(int(inst.flow_t_arr[f]), 0) + int(inst.flow_n[f])
                ord_t = [t for t, _ in sorted(t_vol.items(), key=lambda kv: -kv[1])]
                keep = set(ord_t[: max(2, len(ord_t) // 2)])
                chosen = np.array([f for f in fids_m if int(inst.flow_t_dep[f]) not in keep or int(inst.flow_t_arr[f]) not in keep], dtype=np.int64)
                ban[mc], fm = True, 1.25
            else:
                chosen = self.rng.choice(nf, size=q, replace=False)
        elif op == 6:
            # Large Ruin & Recreate
            wf = np.sqrt(inst.flow_n.astype(np.float64) + 25.0)
            chosen = self.rng.choice(nf, size=min(int(self.rng.integers(42, 78)), nf), replace=False, p=wf / wf.sum())
            fm, r_bon = float(self.rng.choice([0.8, 1.0, 1.5, 2.5])), float(self.rng.choice([0.3, 0.7, 1.0]))
        elif op == 8:
            # Fermeture ciblée de la compagnie au pire ratio coût_fixe/volume (+ libération slots)
            act = [
                (float(int(st.sites_used[:, m].max()) * int(inst.carrier_fixed_cost[m])) / max(float(st.carrier_load[:, m].max()), 1.0), m)
                for m in range(inst.num_carriers) if m != spot_m and st.carrier_load[:, m].max() > 0
            ]
            if act:
                wts = np.array([max(r, 1.0) ** 2 for r, _ in act], dtype=np.float64)
                mc = act[int(self.rng.choice(len(act), p=wts / wts.sum()))][1]
                ban[mc], fm = True, 1.15
                fids_m = [f for f in range(nf) if (st.f_x1[f] > 0 and int(inst.route_carrier[st.f_r1[f]]) == mc) or (st.f_x2[f] > 0 and int(inst.route_carrier[st.f_r2[f]]) == mc)]
                extra = self._low_vol_slots(st, exclude_m=mc, max_slots=2)
                chosen = np.array(sorted(set(fids_m) | set(extra)), dtype=np.int64)
            else:
                chosen = self.rng.choice(nf, size=q, replace=False)
        else:
            # Consolidation site multi-compagnies
            cps = (st.site_refs[:, :spot_m, :].max(axis=0) > 0).sum(axis=0)
            mt = np.flatnonzero(cps >= 3)
            if mt.size > 0:
                tp = int(self.rng.choice(mt))
                fids = [f for f in range(nf) if int(inst.flow_t_dep[f]) == tp or int(inst.flow_t_arr[f]) == tp]
                self.rng.shuffle(fids)
                chosen, fm = np.array(fids[: min(40, len(fids))], dtype=np.int64), float(self.rng.choice([1.6, 2.4, 3.2]))
            else:
                wf = np.sqrt(inst.flow_n.astype(np.float64) + 10.0)
                chosen = self.rng.choice(nf, size=min(q, nf), replace=False, p=wf / wf.sum())

        return np.ascontiguousarray(chosen, dtype=np.int64), ban, fm, r_bon, pref_m

    # -------------------------------------------------------------------------
    # Boucle principale solve()
    # -------------------------------------------------------------------------

    def run(self, time_limit: float = 60.0) -> None:
        """Exécute warm-start + multi-start bi-phase + VND + ALNS + polissage HiGHS."""
        inst = self.inst
        t0 = time.perf_counter()
        hard_dl = t0 + max(1.5, time_limit - 0.8)

        # 1) Warm-start depuis best_solutions/
        existing, ex_cost = self.manager.load_best_with_cost()
        if existing is not None:
            self.best_cost = ex_cost
            ws = self._state_from_sol(existing)
            self.best_state = ws.clone()
            self._submit_if_best(ws, milp_tl=0.0)
            ws = self._run_vnd(ws, min(hard_dl, time.perf_counter() + min(6.5, 0.20 * time_limit)), full=True)
            self._submit_if_best(ws, milp_tl=0.0)

        # 2) Multi-start constructif diversifié (bi-phase + amorçage gros transporteurs)
        ms_cap = 5.0 if existing is not None else 8.0
        ms_frac = 0.13 if existing is not None else 0.22
        ms_dl = min(hard_dl, time.perf_counter() + min(ms_cap, ms_frac * max(1.0, hard_dl - time.perf_counter())))
        nf, spot_m = inst.num_flows, inst.spot_carrier_id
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
        # Identifie les compagnies les plus capacitives (pour amorçage explicite, ex. M3/M1/M4 sur strikes)
        big_cs = sorted([m for m in range(inst.num_carriers) if m != spot_m], key=lambda m: -int(inst.carrier_trans[m]))
        exp_m = max([m for m in range(inst.num_carriers) if m != spot_m], key=lambda m: int(inst.carrier_fixed_cost[m]))

        # (ordre, fm_tail, fm_head, r_bon, noise, ban_m, pref_m)
        configs = [
            (ord_gain, 1.5, 0.05, 0.7, 0.0, -1, -1),
            (ord_vol, 1.5, 0.05, 0.7, 0.0, -1, -1),
            (ord_hub, 1.8, 0.10, 0.8, 0.0, -1, -1),
            (ord_gain, 1.4, 0.05, 0.7, 0.0, -1, big_cs[2] if len(big_cs) > 2 else -1),
            (ord_vol, 1.4, 0.05, 0.7, 0.0, -1, big_cs[3] if len(big_cs) > 3 else -1),
            (ord_reut, 1.4, 0.10, 0.9, 0.0, -1, -1),
            (ord_gain, 2.5, 0.15, 0.7, 0.0, -1, -1),
            (ord_hub, 3.2, None, 0.6, 0.0, -1, -1),
            (ord_gain, 1.4, 0.05, 0.7, 0.0, exp_m, -1),
            (ord_vol, 1.2, 0.05, 0.8, 0.03, -1, -1),
        ]
        elite: list[_SearchState] = [self.best_state.clone()] if self.best_state is not None else []
        for ord_a, fm, hfm, rb, nz, bm, pm in configs:
            if time.perf_counter() >= ms_dl:
                break
            bmask = self.no_ban.copy()
            if bm >= 0:
                bmask[bm] = True
            stc = self._construct(ord_a, fm=fm, r_bon=rb, noise=nz, ban=bmask, head_fm=hfm, pref_m=pm)
            if stc is None:
                continue
            stc = self._run_vnd(stc, min(ms_dl, time.perf_counter() + 0.75), full=True)
            self._submit_if_best(stc, milp_tl=0.0)
            elite.append(stc)
            elite.sort(key=lambda s: s.worst_cost)
            elite = elite[:5]

        if self.best_state is None:
            st_sp = _SearchState(inst)
            for f in range(nf):
                r_sp = int(inst.flow_spot_route[f])
                st_sp.f_r1[f], st_sp.f_x1[f], st_sp.f_r2[f], st_sp.f_x2[f] = r_sp, int(inst.flow_n[f]), r_sp, 0
            _rebuild_state_jit(st_sp.f_r1, st_sp.f_x1, st_sp.f_r2, st_sp.f_x2, self.inst_p, st_sp.pack)
            self._submit_if_best(st_sp, milp_tl=0.0, force_y=True)
        assert self.best_state is not None

        # 3) Boucle ALNS + Recuit Simulé + VND + Polissage HiGHS
        cur = self.best_state.clone()
        cur_c = float(cur.worst_cost)
        alns_t0 = time.perf_counter()
        alns_bud = max(0.5, hard_dl - alns_t0)
        start_t = max(-max(cur_c, 1.0) * 0.015 / math.log(0.5), 1.0)
        end_t = max(start_t * 1e-3, 1.0)

        nd, nr = 9, 3
        dw, rw = np.ones(nd), np.ones(nr)
        dw[5] = 1.6
        dw[8] = 1.6
        ds, rs = np.zeros(nd), np.zeros(nr)
        du, ru = np.zeros(nd, dtype=np.int64), np.zeros(nr, dtype=np.int64)
        stag, reheat, last_ext = 0, 0.0, alns_t0

        while time.perf_counter() < hard_dl:
            now = time.perf_counter()
            prog = min((now - alns_t0) / alns_bud, 1.0)
            temp = max(start_t * ((end_t / start_t) ** prog), reheat)
            reheat *= 0.985

            if now - last_ext >= 8.0:
                last_ext = now
                esol, ecost = self.manager.load_best_with_cost()
                if esol is not None and ecost < self.best_cost - 1e-9:
                    self.best_cost = ecost
                    cur = self._state_from_sol(esol)
                    self.best_state = cur.clone()
                    cur_c, stag = float(cur.worst_cost), 0

            di = int(self.rng.choice(nd, p=dw / dw.sum()))
            ri = int(self.rng.choice(nr, p=rw / rw.sum()))
            du[di] += 1
            ru[ri] += 1

            dest, bmask, fm, rb, pm = self._select_destroy(cur, di)
            if di == 5 and pm >= 0:
                cand = self._wake_carrier_cluster(
                    cur, pm, min(hard_dl, time.perf_counter() + 0.55), mode=int(self.rng.integers(0, 3))
                )
                if cand is None:
                    self.alns_iters += 1
                    stag += 1
                    continue
            else:
                if dest.size == 0:
                    continue
                cand = cur.clone()
                self._remove_flows(cand, dest)
                w = self._weights(cand, sharp=0.015)

                if ri == 0:
                    self._repair(cand, dest[np.argsort(-self.flow_gain_pot[dest])], 0, bmask, False, fm, rb, False, 0.0, w, pref_m=pm)
                elif ri == 1 and dest.size <= 35:
                    self._repair(cand, dest, 1, bmask, False, fm, rb, True, 0.0, w, pref_m=pm)
                else:
                    d_sh = dest.copy()
                    self.rng.shuffle(d_sh)
                    self._repair(cand, d_sh, 0, bmask, False, fm, rb, True, 0.025, w, pref_m=pm)

                if not self._repair_min_trans(cand, bmask, fm=1.0):
                    self.alns_iters += 1
                    stag += 1
                    continue

                if di == 8:
                    _, ev = _vnd_relocate_pass_jit(
                        self._crit_order(cand), cand.f_r1, cand.f_x1, cand.f_r2, cand.f_x2,
                        bmask, True, False, 0.0, self.inst_p, cand.pack, self._weights(cand, sharp=0.01),
                    )
                    self.total_evals += ev
                self._update_reuse(cand, rounds=4)

            if cand.worst_cost < cur_c * 1.03 or di in (5, 6, 8):
                vnd_bud = 0.45 if di in (5, 8) else 0.25
                cand = self._run_vnd(cand, min(hard_dl, time.perf_counter() + vnd_bud), full=False)

            cc = float(cand.worst_cost)
            delta = cc - cur_c
            acc, rew = False, 0.0
            if delta < -1e-9 or (abs(delta) <= 1e-9 and cand.sum_cost < cur.sum_cost):
                acc, rew = True, 5.0
            elif temp > 1e-6 and delta < 40.0 * temp and self.rng.random() < math.exp(-delta / temp):
                acc, rew = True, 1.0

            new_best = False
            if acc:
                cur, cur_c = cand, cc
                if cur_c < self.best_cost * 1.005:
                    pb = self.best_cost
                    pol = self._run_vnd(cur.clone(), min(hard_dl, time.perf_counter() + 0.6), full=True)
                    ec = self._submit_if_best(pol, milp_tl=0.0)
                    if ec < cur_c:
                        cur, cur_c = pol, ec
                    if self.best_cost < pb - 1e-9:
                        new_best, rew, stag = True, 12.0, 0
                        elite.append(pol.clone())
                        elite.sort(key=lambda s: s.worst_cost)
                        elite = elite[:5]

            if not new_best:
                stag += 1
                if stag % 75 == 0:
                    cur = (elite[int(self.rng.integers(0, len(elite)))] if (elite and self.rng.random() < 0.4) else self.best_state).clone()
                    cur_c, reheat = float(cur.worst_cost), start_t * 0.40

            ds[di] += rew
            rs[ri] += rew
            self.alns_iters += 1
            if self.alns_iters % 40 == 0:
                for i in range(nd):
                    if du[i] > 0:
                        dw[i] = max(0.15, 0.75 * dw[i] + 0.25 * (ds[i] / du[i]))
                    ds[i], du[i] = 0.0, 0
                for i in range(nr):
                    if ru[i] > 0:
                        rw[i] = max(0.15, 0.75 * rw[i] + 0.25 * (rs[i] / ru[i]))
                    rs[i], ru[i] = 0.0, 0

        # 4) Polissage final : splits réutilisation + HiGHS MILP exact y
        if self.best_state is not None:
            fin = self.best_state.clone()
            self._vnd_n1_reuse_splits(fin, time.perf_counter() + 0.35)
            self._submit_if_best(fin, milp_tl=0.45, force_y=True)


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 60.0,
    seed: int = 42,
) -> None:
    """Point d'entrée standard du métaheuristique haute vitesse KIRO 2026."""
    _MetaEngine(inst=instance, manager=manager, seed=seed).run(time_limit=time_limit)
