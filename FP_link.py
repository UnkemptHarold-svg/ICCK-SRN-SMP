import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import mpmath

from blending import Blending
from my_parser import parse_rg_structure, parse_rg_file
import re

# ================= 分布 CDF =================
def make_exponential_cdf(rate):
    def cdf(t):
        import numpy as _np
        import mpmath as _mp
        if isinstance(t, (list, _np.ndarray)):
            return 1.0 - _np.exp(-float(rate) * _np.array(t))
        return _mp.mpf(1.0) - _mp.exp(-_mp.mpf(rate) * t)
    return cdf

def make_weibull_cdf(scale, shape):
    def cdf(t):
        import numpy as _np
        import mpmath as _mp
        if isinstance(t, (list, _np.ndarray)):
            t_arr = _np.array(t)
            return 1.0 - _np.exp(-_np.power(t_arr / float(scale), float(shape)))
        return _mp.mpf(1.0) - _mp.exp(-_mp.power(t / _mp.mpf(scale), _mp.mpf(shape)))
    return cdf

def combine_competing_cdfs(cdf_a, cdf_b):
    """
    同一 src->dst 多条计时变迁：竞争合并
    F_eq(t)=1-(1-Fa(t))*(1-Fb(t))
    """
    def cdf_eq(t):
        Fa = cdf_a(t)
        Fb = cdf_b(t)

        if isinstance(Fa, np.ndarray) or isinstance(Fb, np.ndarray):
            Fa = np.asarray(Fa, dtype=float)
            Fb = np.asarray(Fb, dtype=float)
            Fa = np.clip(Fa, 0.0, 1.0)
            Fb = np.clip(Fb, 0.0, 1.0)
            return 1.0 - (1.0 - Fa) * (1.0 - Fb)

        Fa = mpmath.mpf(Fa)
        Fb = mpmath.mpf(Fb)
        if Fa < 0: Fa = mpmath.mpf('0')
        if Fa > 1: Fa = mpmath.mpf('1')
        if Fb < 0: Fb = mpmath.mpf('0')
        if Fb > 1: Fb = mpmath.mpf('1')
        return mpmath.mpf(1) - (mpmath.mpf(1) - Fa) * (mpmath.mpf(1) - Fb)
    return cdf_eq

# ================= RG reachset 解析（若你已有 load_markings，可删） =================

def load_places_and_markings(rg_file):
    with open(rg_file, "r") as f:
        content = f.read()

    # places
    p_section = content.split('_places')[1].split('_transitions')[0]
    places = []
    for line in p_section.splitlines():
        m = re.search(r'\d+:\s*(\w+);', line)
        if m:
            places.append(m.group(1))

    # markings
    rs_section = content.split('_reachset')[1].split('_reachgraph')[0]
    markings = {}
    for line in rs_section.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if '_t' not in parts[0]:
            continue
        s = int(parts[0].split('_')[0])
        tokens = parts[1:]
        vec = [0]*len(places)
        for i, tok in enumerate(tokens[:len(places)]):
            if tok != ':' and tok != '0':
                try:
                    vec[i] = int(tok)
                except:
                    vec[i] = 1
        markings[s] = vec

    return places, markings

def find_edges_by_delta(rg_file, required_delta, must_have=None):
    """
    required_delta: {"Pn_busy":-1, "Pn_idle":+1} 这种
    must_have: ["Pn_busy"] 等
    return: [(src,dst,name,rate), ...]
    """
    n_states, transitions = parse_rg_structure(rg_file)
    places, markings = load_places_and_markings(rg_file)
    idx = {p:i for i,p in enumerate(places)}

    req = {idx[p]: d for p, d in required_delta.items()}
    must = [idx[p] for p in (must_have or [])]

    edges = []
    for src, dst, name, rate in transitions:
        ms = markings[src]
        md = markings[dst]

        # must_have
        ok = True
        for pi in must:
            if ms[pi] <= 0:
                ok = False
                break
        if not ok:
            continue

        delta = [md[k] - ms[k] for k in range(len(places))]

        for k, d in req.items():
            if delta[k] != d:
                ok = False
                break
        if not ok:
            continue

        for k in range(len(places)):
            if k not in req and delta[k] != 0:
                ok = False
                break
        if not ok:
            continue

        edges.append((src, dst, name, rate))

    # 去重（按 src,dst）
    uniq = []
    seen = set()
    for e in edges:
        key = (e[0], e[1])
        if key not in seen:
            uniq.append(e)
            seen.add(key)
    return uniq

# ================= 指标计算 =================
def calculate_throughput_from_edges(solver, edges, label="service"):
    pi = np.asarray(solver._equilibrium, dtype=float)
    mean_k = np.asarray(solver._mean_k, dtype=float)
    P = np.asarray(solver._P, dtype=float)

    thr = 0.0
    for (i, j) in edges:
        if mean_k[i] > 0:
            thr += (pi[i] / mean_k[i]) * P[i, j]

    print(f"==> {label} 稳态吞吐率: {thr:.6f}")
    return thr

def calculate_availability_fast(pi, rg_file, fail_places=('Pn_fail','Pd_fail','Pl_down')):
    if isinstance(fail_places, str):
        fail_places = (fail_places,)

    Q, place_to_states, place_names, n_states = parse_rg_file(rg_file)
    pi = np.asarray(pi, dtype=float)

    fail_states = set()
    for p in fail_places:
        fail_states |= set(place_to_states.get(p, []))

    fail_idx = sorted(fail_states)
    p_fail = float(np.sum(pi[fail_idx])) if fail_idx else 0.0
    av = 1.0 - p_fail
    return av, p_fail

def calculate_transition_throughput_by_name(solver, rg_file, trans_name):
    """
    按变迁名计算吞吐率
    """
    pi = np.asarray(solver._equilibrium, dtype=float)
    mean_k = np.asarray(solver._mean_k, dtype=float)
    P = np.asarray(solver._P, dtype=float)

    _, transitions = parse_rg_structure(rg_file)
    edges = [(i, j) for (i, j, name, rate) in transitions if name == trans_name]

    thr = 0.0
    for i, j in edges:
        if mean_k[i] > 0:
            thr += (pi[i] / mean_k[i]) * P[i, j]

    print(f"{trans_name} throughput = {thr:.6f}")
    return thr


def calculate_place_metrics(pi, rg_file, place_names=("Pn_wait", "Pn_idle", "Pn_busy")):
    """
    计算每个 place 的：
      - P(place > 0)
      - E[tokens in place)
    """
    places, markings = load_places_and_markings(rg_file)
    pi = np.asarray(pi, dtype=float)

    results = {}
    for place in place_names:
        if place not in places:
            print(f"Warning: place {place} 不存在于 RG 文件中")
            continue

        idx = places.index(place)
        util_prob = 0.0
        mean_tokens = 0.0

        for s, vec in markings.items():
            if s >= len(pi):
                continue
            tok = vec[idx]
            if tok > 0:
                util_prob += pi[s]
            mean_tokens += pi[s] * tok

        results[place] = {
            "utilization_prob": util_prob,
            "mean_tokens": mean_tokens
        }

    return results


def summarize_system_metrics_fp_link(solver, rg_file):
    """
    当前 FP_link 模型：
      T0 = T17 + T15
      T17 = T2 + T3 + T7
    """
    pi = np.asarray(solver._equilibrium, dtype=float)

    # 1) 主要吞吐
    x_T0  = calculate_transition_throughput_by_name(solver, rg_file, "T0")
    x_T15 = calculate_transition_throughput_by_name(solver, rg_file, "T15")
    x_T17 = calculate_transition_throughput_by_name(solver, rg_file, "T17")
    x_T2  = calculate_transition_throughput_by_name(solver, rg_file, "T2")
    x_T3  = calculate_transition_throughput_by_name(solver, rg_file, "T3")
    x_T7  = calculate_transition_throughput_by_name(solver, rg_file, "T7")

    # 2) 可用性
    availability, p_fail = calculate_availability_fast(
        pi,
        rg_file,
        fail_places=('Pn_fail', 'Pd_fail', 'Pl_down')
    )

    # 3) queue / idle / busy
    place_metrics = calculate_place_metrics(
        pi,
        rg_file,
        place_names=("Pn_wait", "Pn_idle", "Pn_busy")
    )

    wait_util = place_metrics.get("Pn_wait", {}).get("utilization_prob", np.nan)
    wait_mean = place_metrics.get("Pn_wait", {}).get("mean_tokens", np.nan)

    idle_util = place_metrics.get("Pn_idle", {}).get("utilization_prob", np.nan)
    idle_mean = place_metrics.get("Pn_idle", {}).get("mean_tokens", np.nan)

    busy_util = place_metrics.get("Pn_busy", {}).get("utilization_prob", np.nan)
    busy_mean = place_metrics.get("Pn_busy", {}).get("mean_tokens", np.nan)

    # 4) 守恒检查
    balance_split_diff = x_T0 - (x_T17 + x_T15)
    balance_offload_diff = x_T17 - (x_T2 + x_T3 + x_T7)

    # 5) 比例
    offload_ratio = x_T17 / x_T0 if x_T0 > 0 else np.nan
    local_ratio = x_T15 / x_T0 if x_T0 > 0 else np.nan

    drop_ratio_total = x_T2 / x_T0 if x_T0 > 0 else np.nan
    success_ratio_total = x_T3 / x_T0 if x_T0 > 0 else np.nan
    failure_ratio_total = x_T7 / x_T0 if x_T0 > 0 else np.nan

    drop_ratio_offload = x_T2 / x_T17 if x_T17 > 0 else np.nan
    success_ratio_offload = x_T3 / x_T17 if x_T17 > 0 else np.nan
    failure_ratio_offload = x_T7 / x_T17 if x_T17 > 0 else np.nan

    print("\n=== Final Summary ===")
    print(f"Arrival throughput (T0)       = {x_T0:.6f}")
    print(f"Local throughput (T15)        = {x_T15:.6f}")
    print(f"Offload throughput (T17)      = {x_T17:.6f}")
    print(f"Drop throughput (T2)          = {x_T2:.6f}")
    print(f"Service throughput (T3)       = {x_T3:.6f}")
    print(f"Failure throughput (T7)       = {x_T7:.6f}")
    print(f"Availability                  = {availability:.6f}")
    print(f"P(Fail)                       = {p_fail:.6f}")

    print(f"Pn_wait utilization           = {wait_util:.6f}")
    print(f"Pn_wait mean tokens           = {wait_mean:.6f}")
    print(f"Pn_idle utilization           = {idle_util:.6f}")
    print(f"Pn_idle mean tokens           = {idle_mean:.6f}")
    print(f"Pn_busy utilization           = {busy_util:.6f}")
    print(f"Pn_busy mean tokens           = {busy_mean:.6f}")

    print(f"offload_ratio                 = {offload_ratio:.6f}")
    print(f"local_ratio                   = {local_ratio:.6f}")
    print(f"drop_ratio_total              = {drop_ratio_total:.6f}")
    print(f"success_ratio_total           = {success_ratio_total:.6f}")
    print(f"failure_ratio_total           = {failure_ratio_total:.6f}")

    print(f"drop_ratio_offload            = {drop_ratio_offload:.6f}")
    print(f"success_ratio_offload         = {success_ratio_offload:.6f}")
    print(f"failure_ratio_offload         = {failure_ratio_offload:.6f}")

    print(f"balance_split_diff            = {balance_split_diff:.6f}")
    print(f"balance_offload_diff          = {balance_offload_diff:.6f}")

    return {
        "arrival_throughput_T0": x_T0,
        "local_throughput_T15": x_T15,
        "offload_throughput_T17": x_T17,
        "drop_throughput_T2": x_T2,
        "service_throughput_T3": x_T3,
        "failure_throughput_T7": x_T7,
        "availability": availability,
        "p_fail": p_fail,

        "Pn_wait_utilization": wait_util,
        "Pn_wait_mean_tokens": wait_mean,
        "Pn_idle_utilization": idle_util,
        "Pn_idle_mean_tokens": idle_mean,
        "Pn_busy_utilization": busy_util,
        "Pn_busy_mean_tokens": busy_mean,

        "offload_ratio": offload_ratio,
        "local_ratio": local_ratio,
        "drop_ratio_total": drop_ratio_total,
        "success_ratio_total": success_ratio_total,
        "failure_ratio_total": failure_ratio_total,

        "drop_ratio_offload": drop_ratio_offload,
        "success_ratio_offload": success_ratio_offload,
        "failure_ratio_offload": failure_ratio_offload,

        "balance_split_diff": balance_split_diff,
        "balance_offload_diff": balance_offload_diff
    }

# ================= SMP 求解（每个 T13 rate 一次） =================
def solve_smp_for_rate(rg_file, weibull_params, t13_rate):
    n_states, rg_transitions = parse_rg_structure(rg_file)

    # 1) 找服务完成边（busy->idle）作为 “T3 Weibull” 的替换集合
    service_edges_info = find_edges_by_delta(
        rg_file,
        required_delta={"Pn_busy": -1, "Pn_idle": +1},
        must_have=["Pn_busy"]
    )
    service_edges_set = set((s, d) for (s, d, _, _) in service_edges_info)

    # 2) 构造分布矩阵（含重复边竞争合并）
    func_matrix = [[0] * n_states for _ in range(n_states)]
    scale, shape = weibull_params

    for src, dst, name, rate in rg_transitions:
        # 优先：服务完成边 -> Weibull（相当于你说的 T3）
        if (src, dst) in service_edges_set:
            cdf_func = make_weibull_cdf(scale, shape)
        else:
            # 其它边：指数；其中 T13 用扫描的 t13_rate 覆盖
            use_rate = t13_rate if name == "T13" else rate
            cdf_func = make_exponential_cdf(use_rate)

        if func_matrix[src][dst] == 0:
            func_matrix[src][dst] = cdf_func
        else:
            func_matrix[src][dst] = combine_competing_cdfs(func_matrix[src][dst], cdf_func)

    # 3) Blending 参数（建议按 Weibull 均值定 timespan）
    w_scale, w_shape = weibull_params
    estimated_mean = w_scale * float(mpmath.gamma(1 + 1 / w_shape))
    run_timespan = max(estimated_mean * 50, 1e-3)   # 防止过小
    run_steps = 100000

    solver = Blending(
        stage_num=n_states,
        timespan=run_timespan,
        steps=run_steps,
        max_iter=1000,
        err_tol=1e-6
    )
    solver.add_stage_transitions(func_matrix)
    solver.state_indep_v2()

    # 4) 指标
    service_edges = [(s, d) for (s, d, _, _) in service_edges_info]
    # throughput = calculate_throughput_from_edges(solver, service_edges, label="busy->idle service")
    # availability, p_fail = calculate_availability_fast(solver._equilibrium, rg_file)
    #
    # return throughput, availability, p_fail

    metrics = summarize_system_metrics_fp_link(solver, rg_file)
    return metrics

# ================= 扫描并保存 CSV =================
def sweep_rate_and_save_csv(rg_file, weibull_params, out_csv):
    rates_part1 = np.arange(0.1, 5.0 + 1e-9, 0.1)
    rates_part2 = np.arange(10.0, 400.0 + 1e-9, 5.0)
    rates = np.concatenate([rates_part1, rates_part2])

    results = []

    for r in rates:
        r = float(r)
        print(f"\n=== rate = {r:.2f} ===")
        try:
            row = solve_smp_for_rate(rg_file, weibull_params, r)
            row["scan_rate"] = r
        except Exception as e:
            print("ERROR at rate", r, ":", e)
            row = {
                "scan_rate": r,
                "arrival_throughput_T0": np.nan,
                "local_throughput_T15": np.nan,
                "offload_throughput_T17": np.nan,
                "drop_throughput_T2": np.nan,
                "service_throughput_T3": np.nan,
                "failure_throughput_T7": np.nan,
                "availability": np.nan,
                "p_fail": np.nan,

                "Pn_wait_utilization": np.nan,
                "Pn_wait_mean_tokens": np.nan,
                "Pn_idle_utilization": np.nan,
                "Pn_idle_mean_tokens": np.nan,
                "Pn_busy_utilization": np.nan,
                "Pn_busy_mean_tokens": np.nan,

                "offload_ratio": np.nan,
                "local_ratio": np.nan,
                "drop_ratio_total": np.nan,
                "success_ratio_total": np.nan,
                "failure_ratio_total": np.nan,
                "drop_ratio_offload": np.nan,
                "success_ratio_offload": np.nan,
                "failure_ratio_offload": np.nan,

                "balance_split_diff": np.nan,
                "balance_offload_diff": np.nan
            }

        results.append(row)

    df = pd.DataFrame(results)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved CSV -> {out_csv}")
    return df

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    rg_filename = os.path.join(script_dir, "offload_NotLatest.rg")

    # 保持 T3 = Weibull（你之前的参数）
    weibull_settings = (0.0009, 100)

    out_csv = os.path.join(script_dir, "sweep_link_fp_k100.csv")
    sweep_rate_and_save_csv(rg_filename, weibull_settings, out_csv)
