"""Solveur hybride GPU CUDA (Parallel Tempering CuPy) + Polissage exact Gurobi (KIRO 2026).

Exploite une carte graphique NVIDIA (RTX 4060 via ``cupy.RawKernel``) pour faire
évoluer simultanément ``B = 1024`` chaînes de recuit simulé à températures étagées
(*Parallel Tempering* / échange de répliques) sur tous les scénarios :
- 1 bloc CUDA par chaîne, 1 thread par scénario (``S <= 38``) ;
- utilisation des 48 sites par compagnie encodée en bitmask ``uint64_t`` (``__popcll``) ;
- estimation rapide de la réutilisation sur les sites ``reutil > 0`` ;
- mouvements GPU multi-types : changement de route, ajustement de split, 1↔2 routes,
  double-flux synchronisé et saut de contrat ;
- pont vers Gurobi : évaluation exacte ``y`` (``solve_exact_reuse_gurobi``) sur les
  meilleures solutions GPU distinctes + polissage rapide ``FIXED_E0`` / ``FO_spot``
  sur les meilleures nouvelles topologies de contrats découvertes.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.core.manager import SolutionManager
from src.problem.adapter import Instance, Solution
from src.solvers.diff_matheuristic import (
    _active_mt_set,
    _apply_mipstart,
    _critical_scenarios,
    _is_whole_carrier_instance,
    _spot_and_neighbor_flows,
    build_exact_diff_model,
)
from src.solvers.finisher import solve_exact_reuse_gurobi


_CUDA_SOURCE = r"""
extern "C" {

__device__ __forceinline__ unsigned long long xorshift64(unsigned long long &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

// Kernel 1 : Évaluation complète multi-scénarios en parallèle (1 bloc = 1 chaîne, 1 thread = 1 scénario)
__global__ void eval_batch_kernel(
    const int B,
    const int F,
    const int R,
    const int S,
    const int P,
    const int M,
    const int T,
    const int K_reutil,
    const int spot_m,
    const int* __restrict__ r1_all,
    const int* __restrict__ r2_all,
    const int* __restrict__ x1_all,
    const int* __restrict__ x2_all,
    const int* __restrict__ flow_n,
    const int* __restrict__ route_carrier,
    const int* __restrict__ route_p_dep,
    const int* __restrict__ route_p_arr,
    const int* __restrict__ route_t_dep,
    const int* __restrict__ route_t_arr,
    const long long* __restrict__ route_unit,
    const long long* __restrict__ route_tdep_cost,
    const long long* __restrict__ route_tarr_cost,
    const unsigned char* __restrict__ scen_disabled,
    const int* __restrict__ port_manut,
    const int* __restrict__ carrier_trans,
    const int* __restrict__ carrier_min_trans,
    const int* __restrict__ carrier_max_sites,
    const long long* __restrict__ carrier_fixed,
    const int* __restrict__ site_to_ridx,
    const int* __restrict__ reutil_cap,
    const double* __restrict__ reutil_avg_save,
    double* __restrict__ out_cost,
    double* __restrict__ out_pen,
    int* __restrict__ out_worst_sc
) {
    const int b = blockIdx.x;
    const int s = threadIdx.x;
    if (b >= B) return;

    __shared__ double sh_cost[64];
    __shared__ double sh_pen[64];

    if (s >= S) {
        sh_cost[s] = -1.0;
        sh_pen[s] = 0.0;
    } else {

    int port_load[56];
    int carr_load[12];
    unsigned long long e_mt[12];
    int in_vol[11 * 14];
    int out_vol[11 * 14];

    for (int i = 0; i < P; ++i) port_load[i] = 0;
    for (int m = 0; m < M; ++m) {
        carr_load[m] = 0;
        e_mt[m] = 0ULL;
    }
    const int kr_tot = M * K_reutil;
    for (int i = 0; i < kr_tot; ++i) {
        in_vol[i] = 0;
        out_vol[i] = 0;
    }

    const int base = b * F;
    const unsigned char* dis_s = scen_disabled + ((size_t)s * (size_t)R);

    long long base_cost = 0LL;
    double pen = 0.0;

    for (int f = 0; f < F; ++f) {
        int r1 = r1_all[base + f];
        int r2 = r2_all[base + f];
        int x1 = x1_all[base + f];
        int x2 = x2_all[base + f];
        int nf = flow_n[f];

        unsigned char d1 = dis_s[r1];
        unsigned char d2 = (x2 > 0) ? dis_s[r2] : 1;

        int q1 = 0;
        int q2 = 0;
        if (x2 == 0) {
            if (d1) {
                pen += 50000000.0;
                q1 = nf;
            } else {
                q1 = nf;
            }
        } else {
            if (d1 && d2) {
                pen += 50000000.0;
                q1 = x1;
                q2 = x2;
            } else if (d1) {
                q2 = nf;
            } else if (d2) {
                q1 = nf;
            } else {
                q1 = x1;
                q2 = x2;
            }
        }

        if (q1 > 0) {
            int m = route_carrier[r1];
            int pd = route_p_dep[r1];
            int pa = route_p_arr[r1];
            int td = route_t_dep[r1];
            int ta = route_t_arr[r1];
            port_load[pd] += q1;
            port_load[pa] += q1;
            carr_load[m] += q1;
            e_mt[m] |= (1ULL << td) | (1ULL << ta);
            base_cost += (long long)q1 * route_unit[r1];

            int r_ta = site_to_ridx[ta];
            if (r_ta >= 0) in_vol[m * K_reutil + r_ta] += q1;
            int r_td = site_to_ridx[td];
            if (r_td >= 0) out_vol[m * K_reutil + r_td] += q1;
        }
        if (q2 > 0) {
            int m = route_carrier[r2];
            int pd = route_p_dep[r2];
            int pa = route_p_arr[r2];
            int td = route_t_dep[r2];
            int ta = route_t_arr[r2];
            port_load[pd] += q2;
            port_load[pa] += q2;
            carr_load[m] += q2;
            e_mt[m] |= (1ULL << td) | (1ULL << ta);
            base_cost += (long long)q2 * route_unit[r2];

            int r_ta = site_to_ridx[ta];
            if (r_ta >= 0) in_vol[m * K_reutil + r_ta] += q2;
            int r_td = site_to_ridx[td];
            if (r_td >= 0) out_vol[m * K_reutil + r_td] += q2;
        }
    }

    // Contraintes ports
    for (int p = 0; p < P; ++p) {
        int ov = port_load[p] - port_manut[p];
        if (ov > 0) pen += 35000.0 * (double)ov;
    }

    // Contraintes compagnies + coûts fixes
    long long fixed_cost = 0LL;
    for (int m = 0; m < M; ++m) {
        int cl = carr_load[m];
        int ov = cl - carrier_trans[m];
        if (ov > 0) pen += 35000.0 * (double)ov;
        if (m != spot_m && cl > 0 && cl < carrier_min_trans[m]) {
            pen += 25000.0 * (double)(carrier_min_trans[m] - cl);
        }
        int nsites = __popcll(e_mt[m]);
        int ovs = nsites - carrier_max_sites[m];
        if (ovs > 0) pen += 2000000.0 * (double)ovs;
        fixed_cost += (long long)nsites * carrier_fixed[m];
    }

    // Estimation rapide de l'économie de réutilisation sur les K_reutil sites
    double reuse_save = 0.0;
    for (int rk = 0; rk < K_reutil; ++rk) {
        int cap = reutil_cap[rk];
        int tot_pot = 0;
        for (int m = 0; m < M; ++m) {
            int idx = m * K_reutil + rk;
            int iv = in_vol[idx];
            int ov = out_vol[idx];
            tot_pot += (iv < ov) ? iv : ov;
        }
        int used = (tot_pot < cap) ? tot_pot : cap;
        reuse_save += (double)used * reutil_avg_save[rk];
    }

    sh_cost[s] = (double)(base_cost + fixed_cost) - reuse_save;
    sh_pen[s] = pen;
    }
    __syncthreads();

    if (s == 0) {
        double max_c = -1.0;
        double sum_p = 0.0;
        int w_sc = 0;
        for (int i = 0; i < S; ++i) {
            sum_p += sh_pen[i];
            if (sh_cost[i] > max_c) {
                max_c = sh_cost[i];
                w_sc = i;
            }
        }
        out_cost[b] = max_c;
        out_pen[b] = sum_p;
        out_worst_sc[b] = w_sc;
    }
}

// Kernel 2 : Proposition d'un mouvement sur chaque chaîne b en parallèle
__global__ void propose_move_kernel(
    const int B,
    const int F,
    const int* __restrict__ r1_cur,
    const int* __restrict__ r2_cur,
    const int* __restrict__ x1_cur,
    const int* __restrict__ x2_cur,
    int* __restrict__ r1_prop,
    int* __restrict__ r2_prop,
    int* __restrict__ x1_prop,
    int* __restrict__ x2_prop,
    const int* __restrict__ flow_n,
    const int* __restrict__ flow_offsets,
    const int* __restrict__ flow_routes,
    const int* __restrict__ flow_spot_route,
    const unsigned long long* __restrict__ route_fail_mask,
    unsigned long long* __restrict__ rng_states,
    int* __restrict__ move_f1,
    int* __restrict__ move_f2
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    unsigned long long st = rng_states[b];
    const int base = b * F;

    // 1 ou 2 flux modifiés
    int mtype = (int)(xorshift64(st) % 100ULL);
    int n_edits = (mtype < 80) ? 1 : 2;
    int f_prev = -1;
    move_f1[b] = -1;
    move_f2[b] = -1;

    for (int e = 0; e < n_edits; ++e) {
        int f = (int)(xorshift64(st) % (unsigned long long)F);
        if (f == f_prev) f = (f + 1) % F;
        f_prev = f;
        if (e == 0) move_f1[b] = f;
        else move_f2[b] = f;

        int r1 = r1_cur[base + f];
        int r2 = r2_cur[base + f];
        int x1 = x1_cur[base + f];
        int x2 = x2_cur[base + f];
        int nf = flow_n[f];

        int off0 = flow_offsets[f];
        int deg = flow_offsets[f + 1] - off0;
        int op = (int)(xorshift64(st) % 100ULL);

        if (op < 55 && deg > 1) {
            // Changer r1 ou r2 vers une route GARANTIE compatible (zéro double panne)
            if (x2 == 0) {
                for (int tries = 0; tries < 6; ++tries) {
                    int r_new = flow_routes[off0 + (int)(xorshift64(st) % (unsigned long long)deg)];
                    if (r_new == r1) continue;
                    unsigned long long m_new = route_fail_mask[r_new];
                    if (m_new == 0ULL && (xorshift64(st) & 3ULL) == 0ULL) {
                        r1 = r_new; r2 = r_new; x1 = nf; x2 = 0;
                        break;
                    } else if (nf >= 2 && (route_fail_mask[r1] & m_new) == 0ULL) {
                        r2 = r_new;
                        int frac = 1 + (int)(xorshift64(st) % 9ULL);
                        x1 = (nf * frac) / 10;
                        if (x1 <= 0) x1 = 1;
                        if (x1 >= nf) x1 = nf - 1;
                        x2 = nf - x1;
                        break;
                    }
                }
            } else {
                bool edit_first = ((xorshift64(st) & 1ULL) == 0ULL);
                int r_other = edit_first ? r2 : r1;
                unsigned long long m_other = route_fail_mask[r_other];
                for (int tries = 0; tries < 8; ++tries) {
                    int r_new = flow_routes[off0 + (int)(xorshift64(st) % (unsigned long long)deg)];
                    if (r_new == r_other) continue;
                    if ((route_fail_mask[r_new] & m_other) == 0ULL) {
                        if (edit_first) r1 = r_new;
                        else r2 = r_new;
                        break;
                    }
                }
            }
        } else if (op < 82) {
            // Ajuster le split x1/x2 ou passer 2->1 (si robuste) / 1->2
            if (x2 > 0) {
                int sub = (int)(xorshift64(st) % 100ULL);
                if (sub < 15 && route_fail_mask[r1] == 0ULL) {
                    r2 = r1; x1 = nf; x2 = 0;
                } else if (sub < 30 && route_fail_mask[r2] == 0ULL) {
                    r1 = r2; x1 = nf; x2 = 0;
                } else {
                    int delta_pct = 2 + (int)(xorshift64(st) % 30ULL);
                    int delta = (nf * delta_pct) / 100;
                    if (delta < 1) delta = 1;
                    if (xorshift64(st) & 1ULL) x1 += delta;
                    else x1 -= delta;
                    if (x1 < 1) x1 = 1;
                    if (x1 >= nf) x1 = nf - 1;
                    x2 = nf - x1;
                }
            } else if (deg > 1 && nf >= 2) {
                unsigned long long m1 = route_fail_mask[r1];
                for (int tries = 0; tries < 6; ++tries) {
                    int r_new = flow_routes[off0 + (int)(xorshift64(st) % (unsigned long long)deg)];
                    if (r_new != r1 && (m1 & route_fail_mask[r_new]) == 0ULL) {
                        r2 = r_new;
                        int frac = 1 + (int)(xorshift64(st) % 9ULL);
                        x1 = (nf * frac) / 10;
                        if (x1 <= 0) x1 = 1;
                        if (x1 >= nf) x1 = nf - 1;
                        x2 = nf - x1;
                        break;
                    }
                }
            }
        } else if (deg > 2 && nf >= 2) {
            // Remplacer toute la paire (r1, r2) par une paire garantie sans double panne
            for (int tries = 0; tries < 8; ++tries) {
                int rn1 = flow_routes[off0 + (int)(xorshift64(st) % (unsigned long long)deg)];
                int rn2 = flow_routes[off0 + (int)(xorshift64(st) % (unsigned long long)deg)];
                if (rn1 == rn2) {
                    if (route_fail_mask[rn1] == 0ULL) {
                        r1 = rn1; r2 = rn1; x1 = nf; x2 = 0;
                        break;
                    }
                } else if ((route_fail_mask[rn1] & route_fail_mask[rn2]) == 0ULL) {
                    r1 = rn1; r2 = rn2;
                    int frac = 1 + (int)(xorshift64(st) % 9ULL);
                    x1 = (nf * frac) / 10;
                    if (x1 <= 0) x1 = 1;
                    if (x1 >= nf) x1 = nf - 1;
                    x2 = nf - x1;
                    break;
                }
            }
        }

        r1_prop[base + f] = r1;
        r2_prop[base + f] = r2;
        x1_prop[base + f] = x1;
        x2_prop[base + f] = x2;
    }

    rng_states[b] = st;
}

// Kernel 3 : Acceptation Metropolis + rollback O(1) des 1 ou 2 flux modifiés + mise à jour best
__global__ void accept_or_revert_kernel(
    const int B,
    const int F,
    int* __restrict__ r1_cur,
    int* __restrict__ r2_cur,
    int* __restrict__ x1_cur,
    int* __restrict__ x2_cur,
    int* __restrict__ r1_prop,
    int* __restrict__ r2_prop,
    int* __restrict__ x1_prop,
    int* __restrict__ x2_prop,
    const int* __restrict__ move_f1,
    const int* __restrict__ move_f2,
    double* __restrict__ cur_cost,
    double* __restrict__ cur_pen,
    const double* __restrict__ prop_cost,
    const double* __restrict__ prop_pen,
    const double* __restrict__ temps,
    const double pen_weight,
    double* __restrict__ best_cost,
    int* __restrict__ best_r1,
    int* __restrict__ best_r2,
    int* __restrict__ best_x1,
    int* __restrict__ best_x2,
    unsigned long long* __restrict__ rng_states
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    double e_cur = cur_cost[b] + pen_weight * cur_pen[b];
    double e_prop = prop_cost[b] + pen_weight * prop_pen[b];
    double diff = e_prop - e_cur;

    unsigned long long st = rng_states[b];
    bool accept = false;
    if (diff <= 0.0) {
        accept = true;
    } else {
        double T = temps[b];
        if (T > 1e-6) {
            double p = exp(-diff / T);
            double u = (double)(xorshift64(st) & 0xFFFFFFFFULL) / 4294967296.0;
            if (u < p) accept = true;
        }
    }
    rng_states[b] = st;

    const int base = b * F;
    int f1 = move_f1[b];
    int f2 = move_f2[b];

    if (accept) {
        if (f1 >= 0) {
            r1_cur[base + f1] = r1_prop[base + f1];
            r2_cur[base + f1] = r2_prop[base + f1];
            x1_cur[base + f1] = x1_prop[base + f1];
            x2_cur[base + f1] = x2_prop[base + f1];
        }
        if (f2 >= 0) {
            r1_cur[base + f2] = r1_prop[base + f2];
            r2_cur[base + f2] = r2_prop[base + f2];
            x1_cur[base + f2] = x1_prop[base + f2];
            x2_cur[base + f2] = x2_prop[base + f2];
        }
        cur_cost[b] = prop_cost[b];
        cur_pen[b] = prop_pen[b];

        if (prop_pen[b] <= 1e-6 && prop_cost[b] < best_cost[b]) {
            best_cost[b] = prop_cost[b];
            for (int f = 0; f < F; ++f) {
                best_r1[base + f] = r1_cur[base + f];
                best_r2[base + f] = r2_cur[base + f];
                best_x1[base + f] = x1_cur[base + f];
                best_x2[base + f] = x2_cur[base + f];
            }
        }
    } else {
        // Rollback O(1) dans prop pour qu'il reste synchronisé avec cur
        if (f1 >= 0) {
            r1_prop[base + f1] = r1_cur[base + f1];
            r2_prop[base + f1] = r2_cur[base + f1];
            x1_prop[base + f1] = x1_cur[base + f1];
            x2_prop[base + f1] = x2_cur[base + f1];
        }
        if (f2 >= 0) {
            r1_prop[base + f2] = r1_cur[base + f2];
            r2_prop[base + f2] = r2_cur[base + f2];
            x1_prop[base + f2] = x1_cur[base + f2];
            x2_prop[base + f2] = x2_cur[base + f2];
        }
    }
}

}
"""


def _encode_solution_arrays(
    instance: Instance, x_map: dict[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convertit un ``x_map`` en tableaux compacts ``(r1, r2, x1, x2)`` de taille ``F``."""
    F = instance.num_flows
    r1 = np.zeros(F, dtype=np.int32)
    r2 = np.zeros(F, dtype=np.int32)
    x1 = np.zeros(F, dtype=np.int32)
    x2 = np.zeros(F, dtype=np.int32)
    for fid in range(F):
        rs = instance.flow_routes[fid]
        active = [(int(r), int(x_map.get(int(r), 0))) for r in rs if x_map.get(int(r), 0) > 0]
        if len(active) == 1:
            r1[fid] = active[0][0]
            r2[fid] = active[0][0]
            x1[fid] = active[0][1]
            x2[fid] = 0
        elif len(active) >= 2:
            r1[fid] = active[0][0]
            x1[fid] = active[0][1]
            r2[fid] = active[1][0]
            x2[fid] = active[1][1]
        else:
            sr = int(instance.flow_spot_route[fid])
            r1[fid] = sr
            r2[fid] = sr
            x1[fid] = int(instance.flow_n[fid])
            x2[fid] = 0
    return r1, r2, x1, x2


def _decode_solution_arrays(
    r1: np.ndarray, r2: np.ndarray, x1: np.ndarray, x2: np.ndarray
) -> dict[int, int]:
    """Reconvertit ``(r1, r2, x1, x2)`` en dictionnaire ``x_map``."""
    xm: dict[int, int] = {}
    for f in range(len(r1)):
        q1 = int(x1[f])
        q2 = int(x2[f])
        if q1 > 0:
            xm[int(r1[f])] = q1
        if q2 > 0:
            xm[int(r2[f])] = q2
    return xm


def _polish_topology_gurobi(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    seed_x: dict[int, int],
    time_limit: float,
    threads: int,
    seed: int,
) -> tuple[dict[int, int], float]:
    """Polissage express Gurobi (FIXED_E0 + FO_spot) sur une topologie découverte par GPU."""
    whole_c = _is_whole_carrier_instance(instance)
    reuse_scens = (
        set(range(instance.num_scenarios))
        if whole_c
        else _critical_scenarios(instance, seed_x, top_k=14)
    )
    mdl, h = build_exact_diff_model(
        instance, allowed_routes=None, exact_reuse_scens=reuse_scens
    )
    best_x = dict(seed_x)
    best_c = float("inf")
    try:
        routes_b = h["routes"]
        u_b, x_b, e0_b = h["u"], h["x"], h["e0"]
        x_list = [x_b[r] for r in routes_b]
        orig_u = {r: (u_b[r].LB, u_b[r].UB) for r in routes_b}
        orig_x = {r: (x_b[r].LB, x_b[r].UB) for r in routes_b}
        mdl.Params.OutputFlag = 0
        mdl.Params.Method = 2
        mdl.Params.MIPFocus = 1
        mdl.Params.Heuristics = 0.45
        mdl.Params.Threads = threads
        mdl.Params.Seed = seed

        # Passe 1 : FIXED_E0 global sur la topologie GPU
        act_mt = _active_mt_set(instance, best_x)
        for key, ev in e0_b.items():
            v = 1.0 if key in act_mt else 0.0
            ev.LB, ev.UB = 0.0, v
        for r in routes_b:
            u_b[r].LB, u_b[r].UB = orig_u[r]
            x_b[r].LB, x_b[r].UB = orig_x[r]
        _apply_mipstart(h, best_x)
        mdl.Params.TimeLimit = max(5.0, time_limit * 0.55)
        mdl.optimize()
        if mdl.SolCount > 0:
            xm = {routes_b[i]: int(round(float(v.X))) for i, v in enumerate(x_list) if float(v.X) > 0.5}
            ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.0)
            cand = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, cand)
            if chk.feasible:
                best_x, best_c = xm, float(chk.cost)
                manager.submit(cand, solver_name="gpu_basin_search")

        # Passe 2 : FO_spot (120 flux libres, contrats libres)
        for ev in e0_b.values():
            ev.LB, ev.UB = 0.0, 1.0
        free_f = set(_spot_and_neighbor_flows(instance, best_x, 120))
        for r in routes_b:
            fid = int(instance.route_flow[r])
            qty = int(best_x.get(r, 0))
            if fid in free_f:
                u_b[r].LB, u_b[r].UB = orig_u[r]
                x_b[r].LB, x_b[r].UB = orig_x[r]
            else:
                uv = 1.0 if qty > 0 else 0.0
                u_b[r].LB, u_b[r].UB = uv, uv
                x_b[r].LB, x_b[r].UB = float(qty), float(qty)
        _apply_mipstart(h, best_x)
        mdl.Params.TimeLimit = max(5.0, time_limit * 0.45)
        mdl.optimize()
        if mdl.SolCount > 0:
            xm = {routes_b[i]: int(round(float(v.X))) for i, v in enumerate(x_list) if float(v.X) > 0.5}
            ym = solve_exact_reuse_gurobi(instance, xm, time_limit=1.0)
            cand = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, cand)
            if chk.feasible and chk.cost < best_c:
                best_x, best_c = xm, float(chk.cost)
                manager.submit(cand, solver_name="gpu_basin_search")
    finally:
        mdl.dispose()
    return best_x, best_c


def solve(
    instance: Instance,
    manager: SolutionManager[Instance, Solution],
    time_limit: float = 120.0,
    seed: int = 42,
) -> None:
    """Exécute Parallel Tempering sur GPU CUDA + polissage exact Gurobi sur les top topologies."""
    import cupy as cp

    t0 = time.perf_counter()
    deadline = t0 + max(25.0, time_limit)
    rng = np.random.default_rng(seed)

    cur_sol, cur_cost = manager.load_best_with_cost()
    if cur_sol is None:
        return

    F = instance.num_flows
    R = instance.num_routes
    S = instance.num_scenarios
    P = instance.num_ports
    M = instance.num_carriers
    T = instance.num_sites
    B = 1024

    # Compilation / récupération des kernels CUDA
    mod = cp.RawModule(code=_CUDA_SOURCE)
    eval_k = mod.get_function("eval_batch_kernel")
    prop_k = mod.get_function("propose_move_kernel")
    acc_k = mod.get_function("accept_or_revert_kernel")

    # Précalculs constants transférés une fois sur VRAM
    reutil_sites = np.flatnonzero(instance.site_reutil > 0).astype(np.int32)
    K_reutil = int(len(reutil_sites))
    site_to_ridx = np.full(T, -1, dtype=np.int32)
    for idx, t_id in enumerate(reutil_sites):
        site_to_ridx[int(t_id)] = idx
    reutil_cap = instance.site_reutil[reutil_sites].astype(np.int32)
    reutil_avg_save = np.zeros(K_reutil, dtype=np.float64)
    for idx, t_id in enumerate(reutil_sites):
        tc = instance.truck_cost[int(t_id)]
        valid = tc[tc >= 0]
        reutil_avg_save[idx] = float(2.0 * np.median(valid)) if valid.size > 0 else 0.0
    route_is_robust = (~np.any(instance.scenario_disabled, axis=0)).astype(np.uint8)
    route_fail_mask = np.zeros(R, dtype=np.uint64)
    for sc in range(S):
        route_fail_mask |= instance.scenario_disabled[sc].astype(np.uint64) << np.uint64(sc)

    d_flow_n = cp.asarray(instance.flow_n.astype(np.int32))
    d_flow_offsets = cp.asarray(instance.flow_route_offsets.astype(np.int32))
    d_flow_routes = cp.asarray(instance.flow_route_indices.astype(np.int32))
    d_flow_spot = cp.asarray(instance.flow_spot_route.astype(np.int32))
    d_route_carrier = cp.asarray(instance.route_carrier.astype(np.int32))
    d_route_p_dep = cp.asarray(instance.route_p_dep.astype(np.int32))
    d_route_p_arr = cp.asarray(instance.route_p_arr.astype(np.int32))
    d_route_t_dep = cp.asarray(instance.route_t_dep.astype(np.int32))
    d_route_t_arr = cp.asarray(instance.route_t_arr.astype(np.int32))
    d_route_unit = cp.asarray(instance.route_unit_cost.astype(np.int64))
    d_route_tdep_c = cp.asarray(instance.route_truck_dep_cost.astype(np.int64))
    d_route_tarr_c = cp.asarray(instance.route_truck_arr_cost.astype(np.int64))
    d_scen_dis = cp.asarray(instance.scenario_disabled.astype(np.uint8))
    d_port_manut = cp.asarray(instance.port_manut.astype(np.int32))
    d_carr_trans = cp.asarray(instance.carrier_trans.astype(np.int32))
    d_carr_min = cp.asarray(instance.carrier_min_trans_int.astype(np.int32))
    d_carr_maxs = cp.asarray(instance.carrier_max_sites.astype(np.int32))
    d_carr_fixed = cp.asarray(instance.carrier_fixed_cost.astype(np.int64))
    d_site_to_ridx = cp.asarray(site_to_ridx)
    d_reutil_cap = cp.asarray(reutil_cap)
    d_reutil_avg_save = cp.asarray(reutil_avg_save)
    d_route_fail_mask = cp.asarray(route_fail_mask)

    # Initialisation diversifiée des B=1024 chaînes autour du record courant
    base_r1, base_r2, base_x1, base_x2 = _encode_solution_arrays(instance, cur_sol.x)
    h_r1 = np.tile(base_r1, (B, 1))
    h_r2 = np.tile(base_r2, (B, 1))
    h_x1 = np.tile(base_x1, (B, 1))
    h_x2 = np.tile(base_x2, (B, 1))

    # Perturbe 75 % des chaînes initiales pour explorer des bassins variés
    for b in range(B // 4, B):
        n_kick = int(rng.integers(2, 18))
        kicked_flows = rng.choice(F, size=n_kick, replace=False)
        for fid in kicked_flows:
            rs = instance.flow_routes[int(fid)]
            if len(rs) < 2:
                continue
            nf = int(instance.flow_n[int(fid)])
            r_a = int(rng.choice(rs))
            if route_is_robust[r_a] and rng.random() < 0.35:
                h_r1[b, fid] = r_a
                h_r2[b, fid] = r_a
                h_x1[b, fid] = nf
                h_x2[b, fid] = 0
            elif nf >= 2:
                r_b = int(rng.choice(rs))
                if r_b == r_a:
                    r_b = int(instance.flow_spot_route[int(fid)])
                if r_b != r_a:
                    h_r1[b, fid] = r_a
                    h_r2[b, fid] = r_b
                    q1 = max(1, min(nf - 1, int(nf * rng.uniform(0.15, 0.85))))
                    h_x1[b, fid] = q1
                    h_x2[b, fid] = nf - q1

    d_r1_cur = cp.asarray(h_r1)
    d_r2_cur = cp.asarray(h_r2)
    d_x1_cur = cp.asarray(h_x1)
    d_x2_cur = cp.asarray(h_x2)
    d_r1_prop = d_r1_cur.copy()
    d_r2_prop = d_r2_cur.copy()
    d_x1_prop = d_x1_cur.copy()
    d_x2_prop = d_x2_cur.copy()

    d_best_r1 = d_r1_cur.copy()
    d_best_r2 = d_r2_cur.copy()
    d_best_x1 = d_x1_cur.copy()
    d_best_x2 = d_x2_cur.copy()

    d_cur_cost = cp.zeros(B, dtype=cp.float64)
    d_cur_pen = cp.zeros(B, dtype=cp.float64)
    d_prop_cost = cp.zeros(B, dtype=cp.float64)
    d_prop_pen = cp.zeros(B, dtype=cp.float64)
    d_worst_sc = cp.zeros(B, dtype=cp.int32)
    d_move_f1 = cp.zeros(B, dtype=cp.int32)
    d_move_f2 = cp.zeros(B, dtype=cp.int32)

    # Échelle géométrique de températures (Parallel Tempering : froid -> chaud)
    temps_np = np.geomspace(500.0, 2_500_000.0, B).astype(np.float64)
    temps_np[: B // 16] = 0.0  # 64 chaînes en descente pure (T = 0)
    d_temps = cp.asarray(temps_np)

    rng_init = rng.integers(1, (1 << 62) - 1, size=B, dtype=np.uint64)
    d_rng = cp.asarray(rng_init)

    tpb_eval = 64  # couvre S <= 38 dans un seul bloc
    tpb_flat = 256
    blocks_flat = (B + tpb_flat - 1) // tpb_flat

    # Évaluation initiale
    eval_k(
        (B,),
        (tpb_eval,),
        (
            B, F, R, S, P, M, T, K_reutil, instance.spot_carrier_id,
            d_r1_cur, d_r2_cur, d_x1_cur, d_x2_cur,
            d_flow_n, d_route_carrier, d_route_p_dep, d_route_p_arr,
            d_route_t_dep, d_route_t_arr, d_route_unit, d_route_tdep_c, d_route_tarr_c,
            d_scen_dis, d_port_manut, d_carr_trans, d_carr_min, d_carr_maxs,
            d_carr_fixed, d_site_to_ridx, d_reutil_cap, d_reutil_avg_save,
            d_cur_cost, d_cur_pen, d_worst_sc,
        ),
    )
    d_best_cost = cp.where(d_cur_pen <= 1e-6, d_cur_cost, cp.float64(1e18))
    cp.cuda.Stream.null.synchronize()
    print(f"[gpu_basin:{instance.name}] Kernels prêts en {time.perf_counter()-t0:.2f}s (B={B})", flush=True)

    gpu_budget = min(time_limit * 0.55, max(15.0, time_limit - 35.0))
    gpu_end = t0 + gpu_budget
    total_evals = B
    step = 0
    best_exact_cost = float(cur_cost)
    seen_sigs: set[frozenset[tuple[int, int]]] = {frozenset(_active_mt_set(instance, cur_sol.x))}
    candidate_pool: list[tuple[float, dict[int, int]]] = []

    while time.perf_counter() < gpu_end:
        burst_steps = 150
        progress = min(1.0, (time.perf_counter() - t0) / max(1.0, gpu_budget))
        pen_weight = 1.0 + 4.0 * progress
        # Refroidissement progressif des températures pour converger dans les bassins découverts
        cool_factor = max(0.05, 1.0 - 0.85 * progress)
        d_temps_eff = d_temps * np.float64(cool_factor)

        for _ in range(burst_steps):
            prop_k(
                (blocks_flat,),
                (tpb_flat,),
                (
                    B, F,
                    d_r1_cur, d_r2_cur, d_x1_cur, d_x2_cur,
                    d_r1_prop, d_r2_prop, d_x1_prop, d_x2_prop,
                    d_flow_n, d_flow_offsets, d_flow_routes, d_flow_spot,
                    d_route_fail_mask, d_rng, d_move_f1, d_move_f2,
                ),
            )
            eval_k(
                (B,),
                (tpb_eval,),
                (
                    B, F, R, S, P, M, T, K_reutil, instance.spot_carrier_id,
                    d_r1_prop, d_r2_prop, d_x1_prop, d_x2_prop,
                    d_flow_n, d_route_carrier, d_route_p_dep, d_route_p_arr,
                    d_route_t_dep, d_route_t_arr, d_route_unit, d_route_tdep_c, d_route_tarr_c,
                    d_scen_dis, d_port_manut, d_carr_trans, d_carr_min, d_carr_maxs,
                    d_carr_fixed, d_site_to_ridx, d_reutil_cap, d_reutil_avg_save,
                    d_prop_cost, d_prop_pen, d_worst_sc,
                ),
            )
            acc_k(
                (blocks_flat,),
                (tpb_flat,),
                (
                    B, F,
                    d_r1_cur, d_r2_cur, d_x1_cur, d_x2_cur,
                    d_r1_prop, d_r2_prop, d_x1_prop, d_x2_prop,
                    d_move_f1, d_move_f2,
                    d_cur_cost, d_cur_pen, d_prop_cost, d_prop_pen,
                    d_temps_eff, np.float64(pen_weight),
                    d_best_cost, d_best_r1, d_best_r2, d_best_x1, d_best_x2,
                    d_rng,
                ),
            )
            step += 1
            total_evals += B

        cp.cuda.Stream.null.synchronize()

        # Élitisme 100 % GPU (sans interrompre par Gurobi pendant la phase chaude)
        cur_c_h = cp.asnumpy(d_cur_cost)
        cur_p_h = cp.asnumpy(d_cur_pen)
        best_c_h = cp.asnumpy(d_best_cost)
        feas_idx = np.flatnonzero(best_c_h < 1e17)
        if feas_idx.size >= 4:
            elites = feas_idx[np.argsort(best_c_h[feas_idx])[:16]]
            energies = cur_c_h + pen_weight * cur_p_h
            worst_chains = np.argsort(energies)[-32:]
            src_idx = rng.choice(elites, size=len(worst_chains), replace=True)
            d_src = cp.asarray(src_idx.astype(np.int32))
            d_dst = cp.asarray(worst_chains.astype(np.int32))
            d_r1_cur[d_dst] = d_best_r1[d_src]
            d_r2_cur[d_dst] = d_best_r2[d_src]
            d_x1_cur[d_dst] = d_best_x1[d_src]
            d_x2_cur[d_dst] = d_best_x2[d_src]
            d_r1_prop[d_dst] = d_r1_cur[d_dst]
            d_r2_prop[d_dst] = d_r2_cur[d_dst]
            d_x1_prop[d_dst] = d_x1_cur[d_dst]
            d_x2_prop[d_dst] = d_x2_cur[d_dst]
            d_cur_cost[d_dst] = d_best_cost[d_src]
            d_cur_pen[d_dst] = 0.0

    elapsed_gpu = time.perf_counter() - t0
    best_c_h = cp.asnumpy(d_best_cost)
    feas_idx = np.flatnonzero(best_c_h < 1e17)
    if feas_idx.size > 0:
        order = feas_idx[np.argsort(best_c_h[feas_idx])]
        br1_h = cp.asnumpy(d_best_r1[order])
        br2_h = cp.asnumpy(d_best_r2[order])
        bx1_h = cp.asnumpy(d_best_x1[order])
        bx2_h = cp.asnumpy(d_best_x2[order])
        for k_i in range(len(order)):
            if len(candidate_pool) >= 8:
                break
            xm = _decode_solution_arrays(br1_h[k_i], br2_h[k_i], bx1_h[k_i], bx2_h[k_i])
            sig = frozenset(_active_mt_set(instance, xm))
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            ym = solve_exact_reuse_gurobi(instance, xm, time_limit=0.6)
            cand = Solution(x=xm, y=ym)
            chk = manager.adapter.check_solution(instance, cand)
            if chk.feasible:
                candidate_pool.append((float(chk.cost), xm))
                if chk.cost < best_exact_cost - 1.0:
                    best_exact_cost = float(chk.cost)
                    acc, _ = manager.submit(cand, solver_name="gpu_basin_search")
                    tag = " *** RECORD ***" if acc else ""
                    print(
                        f"[gpu_basin:{instance.name}] exact={best_exact_cost:,.0f} (t={time.perf_counter()-t0:.1f}s){tag}",
                        flush=True,
                    )

    print(
        f"[gpu_basin:{instance.name}] Phase GPU terminée : {total_evals:,} évals "
        f"({total_evals / max(elapsed_gpu, 0.1):,.0f} évals/s) | "
        f"{feas_idx.size}/{B} chaînes faisables | {len(candidate_pool)} nouvelles topologies",
        flush=True,
    )

    # Phase 2 : Polissage exact Gurobi sur les top topologies découvertes par GPU
    candidate_pool.sort(key=lambda item: item[0])
    top_to_polish = [xm for _, xm in candidate_pool[:3]]
    for idx, xm in enumerate(top_to_polish):
        rem = deadline - time.perf_counter()
        if rem < 14.0:
            break
        per_tl = min(28.0, rem / max(1, len(top_to_polish) - idx))
        px, pc = _polish_topology_gurobi(
            instance, manager, xm, time_limit=per_tl, threads=14, seed=seed + 37 * idx
        )
        print(
            f"[gpu_basin:{instance.name}] Polish GPU topo #{idx+1} -> {pc:,.0f} "
            f"(t={time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
