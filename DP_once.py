import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import mpmath
import re

from blending import Blending
from my_parser import parse_rg_structure, parse_rg_file


# =========================================================
# 1. 分布定义
# =========================================================
def make_exponential_cdf(rate):
    def cdf(t):
        if isinstance(t, (np.ndarray, list)):
            t = np.array(t, dtype=float)
            if float(rate) <= 0:
                return np.zeros_like(t)
            return 1.0 - np.exp(-float(rate) * t)
        else:
            if float(rate) <= 0:
                return mpmath.mpf("0")
            return mpmath.mpf(1.0) - mpmath.exp(-mpmath.mpf(rate) * t)
    return cdf


def make_weibull_cdf(scale, shape):
    def cdf(t):
        if isinstance(t, (np.ndarray, list)):
            t_arr = np.array(t, dtype=float)
            return 1.0 - np.exp(-np.power(t_arr / float(scale), float(shape)))
        else:
            return mpmath.mpf(1.0) - mpmath.exp(
                -mpmath.power(t / mpmath.mpf(scale), mpmath.mpf(shape))
            )
    return cdf


def combine_competing_cdfs(cdf_a, cdf_b):
    """
    同一 src->dst 多条 timed 边时，做竞争合并：
    F_eq(t) = 1 - (1-Fa(t))(1-Fb(t))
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
        if Fa < 0: Fa = mpmath.mpf("0")
        if Fa > 1: Fa = mpmath.mpf("1")
        if Fb < 0: Fb = mpmath.mpf("0")
        if Fb > 1: Fb = mpmath.mpf("1")
        return mpmath.mpf(1) - (mpmath.mpf(1) - Fa) * (mpmath.mpf(1) - Fb)

    return cdf_eq


# =========================================================
# 2. RG 解析辅助
# =========================================================
def load_markings(rg_file):
    with open(rg_file, "r", encoding="utf-8") as f:
        content = f.read()

    # places
    p_section = content.split("_places")[1].split("_transitions")[0]
    places = []
    for line in p_section.splitlines():
        m = re.search(r"\d+:\s*(\w+);", line)
        if m:
            places.append(m.group(1))

    # reachset
    rs_section = content.split("_reachset")[1].split("_reachgraph")[0]
    markings = {}

    for line in rs_section.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if "_t" not in parts[0]:
            continue

        state_id = int(parts[0].split("_")[0])
        tokens = parts[1:]

        vec = [0] * len(places)
        for i, tok in enumerate(tokens[:len(places)]):
            if tok != ":" and tok != "0":
                try:
                    vec[i] = int(tok)
                except:
                    vec[i] = 1
        markings[state_id] = vec

    return places, markings


def find_merged_service_edges(rg_file, p0_name="P0", p2_name="P2"):
    """
    找出表示 T1 完成后，立即由 t0 从 queue 补位的 MERGED 边：
      - name == MERGED
      - src: P0>0 且 P2>0
      - dst: P0 = src.P0 - 1, P2 = src.P2
    """
    places, markings = load_markings(rg_file)
    idx_p0 = places.index(p0_name)
    idx_p2 = places.index(p2_name)

    _, transitions = parse_rg_structure(rg_file)

    edges = []
    for src, dst, name, rate in transitions:
        if name != "MERGED":
            continue

        ms = markings[src]
        md = markings[dst]

        if ms[idx_p0] > 0 and ms[idx_p2] > 0:
            if md[idx_p0] == ms[idx_p0] - 1 and md[idx_p2] == ms[idx_p2]:
                edges.append((src, dst, name, rate))

    # 去重
    uniq = []
    seen = set()
    for e in edges:
        key = (e[0], e[1])
        if key not in seen:
            uniq.append(e)
            seen.add(key)

    return uniq


# =========================================================
# 3. SMP 求解
# =========================================================
def solve_smp_from_rg(rg_file, t3_weibull_params, service_trans_name="T1"):
    """
    把 service_trans_name (默认 T1) 替换为 Weibull，其余保持 rg 中原始指数率
    """
    print(f"--- Parsing RG: {rg_file} ---")
    n_states, rg_transitions = parse_rg_structure(rg_file)
    print(f"states = {n_states}, transitions = {len(rg_transitions)}")

    func_matrix = [[0] * n_states for _ in range(n_states)]

    scale, shape = t3_weibull_params
    replace_count = 0

    for src, dst, name, rate in rg_transitions:
        if name == service_trans_name or name == "MERGED":
            cdf_func = make_weibull_cdf(scale, shape)
            replace_count += 1
        else:
            cdf_func = make_exponential_cdf(rate)

        if func_matrix[src][dst] == 0:
            func_matrix[src][dst] = cdf_func
        else:
            func_matrix[src][dst] = combine_competing_cdfs(func_matrix[src][dst], cdf_func)

    print(f"Replaced {replace_count} edges of {service_trans_name} with Weibull(scale={scale}, shape={shape})")

    estimated_mean = scale * float(mpmath.gamma(1 + 1 / shape))
    run_timespan = max(estimated_mean * 50, 1e-3)
    run_steps = 100000

    print(f"--- Solving SMP (timespan={run_timespan:.6f}, steps={run_steps}) ---")

    solver = Blending(
        stage_num=n_states,
        timespan=run_timespan,
        steps=run_steps,
        max_iter=1000,
        err_tol=1e-6
    )
    solver.add_stage_transitions(func_matrix)
    solver.state_indep_v2()

    return solver


# =========================================================
# 4. 吞吐量 / 利用率 / 可用性
# =========================================================
def calculate_transition_throughput_by_name(solver, rg_file, trans_name):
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


def calculate_throughput_from_edges(solver, edges, label="custom_edges"):
    pi = np.asarray(solver._equilibrium, dtype=float)
    mean_k = np.asarray(solver._mean_k, dtype=float)
    P = np.asarray(solver._P, dtype=float)

    thr = 0.0
    for i, j in edges:
        if mean_k[i] > 0:
            thr += (pi[i] / mean_k[i]) * P[i, j]

    print(f"{label} throughput = {thr:.6f}")
    return thr


def calculate_place_metrics(pi, rg_file, place_names=("P0", "P2")):
    """
    对每个 place 输出：
      - P(place > 0)
      - E[tokens in place)
    """
    places, markings = load_markings(rg_file)
    pi = np.asarray(pi, dtype=float)

    results = {}

    for place in place_names:
        if place not in places:
            print(f"Warning: place {place} not found")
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

        print(f"{place}:")
        print(f"  P({place} > 0)       = {util_prob:.6f}")
        print(f"  E[tokens in {place}) = {mean_tokens:.6f}")

    return results


def calculate_availability_fast(pi, rg_file, fail_places=("P7",)):
    """
    默认把 P7 当作 fail place
    如果你的 fail place 名字不同，改 fail_places 即可
    """
    if isinstance(fail_places, str):
        fail_places = (fail_places,)

    _, place_to_states, place_names, n_states = parse_rg_file(rg_file)
    pi = np.asarray(pi, dtype=float)

    fail_states = set()
    for p in fail_places:
        fail_states |= set(place_to_states.get(p, []))

    fail_idx = sorted(fail_states)
    p_fail = float(np.sum(pi[fail_idx])) if fail_idx else 0.0
    availability = 1.0 - p_fail

    print(f"P(Fail) = {p_fail:.6f}")
    print(f"Availability = {availability:.6f}")

    return availability, p_fail


# =========================================================
# 5. 正确的总服务吞吐 + 流量守恒
# =========================================================
def verify_flow_balance_for_queue_busy_system(solver, rg_file, p0_name="P0", p2_name="P2"):
    x_T0 = calculate_transition_throughput_by_name(solver, rg_file, "T0")
    x_T2 = calculate_transition_throughput_by_name(solver, rg_file, "T2")
    x_T1 = calculate_transition_throughput_by_name(solver, rg_file, "T1")
    x_T9 = calculate_transition_throughput_by_name(solver, rg_file, "T9")

    merged_service_info = find_merged_service_edges(rg_file, p0_name=p0_name, p2_name=p2_name)
    merged_service_edges = [(i, j) for (i, j, _, _) in merged_service_info]

    x_MERGED = calculate_throughput_from_edges(
        solver,
        merged_service_edges,
        label="MERGED_service"
    )

    x_service_total = x_T1 + x_MERGED
    rhs = x_T2 + x_T9 + x_service_total
    diff = x_T0 - rhs

    print("\n=== Flow balance check ===")
    print(f"T0                  = {x_T0:.6f}")
    print(f"T2                  = {x_T2:.6f}")
    print(f"T9                  = {x_T9:.6f}")
    print(f"T1_only             = {x_T1:.6f}")
    print(f"MERGED_service      = {x_MERGED:.6f}")
    print(f"T1_total            = {x_service_total:.6f}")
    print(f"T2 + T9 + T1_total  = {rhs:.6f}")
    print(f"difference          = {diff:.6f}")

    return {
        "T0": x_T0,
        "T2": x_T2,
        "T9": x_T9,
        "T1_only": x_T1,
        "MERGED_service": x_MERGED,
        "T1_total": x_service_total,
        "rhs": rhs,
        "difference": diff,
    }


# =========================================================
# 6. 总结输出模块
# =========================================================
def summarize_system_metrics(solver, rg_file, queue_place="P0", busy_place="P2", fail_places=("P7",)):
    pi = np.asarray(solver._equilibrium, dtype=float)

    # queue / busy 利用率
    place_metrics = calculate_place_metrics(
        pi,
        rg_file,
        place_names=(queue_place, busy_place)
    )

    # 正确吞吐
    balance = verify_flow_balance_for_queue_busy_system(
        solver,
        rg_file,
        p0_name=queue_place,
        p2_name=busy_place
    )

    # 可用性
    availability, p_fail = calculate_availability_fast(
        pi,
        rg_file,
        fail_places=fail_places
    )

    print("\n=== Final Summary ===")
    print(f"Arrival throughput (T0)       = {balance['T0']:.6f}")
    print(f"Drop throughput (T2)          = {balance['T2']:.6f}")
    print(f"Failure throughput (T9)       = {balance['T9']:.6f}")
    print(f"Service throughput (T1_only)  = {balance['T1_only']:.6f}")
    print(f"Service throughput (MERGED)   = {balance['MERGED_service']:.6f}")
    print(f"Service throughput (TOTAL)    = {balance['T1_total']:.6f}")
    print(f"Availability                  = {availability:.6f}")
    print(f"P(Fail)                       = {p_fail:.6f}")

    if queue_place in place_metrics:
        print(f"{queue_place} utilization      = {place_metrics[queue_place]['utilization_prob']:.6f}")
        print(f"{queue_place} mean tokens      = {place_metrics[queue_place]['mean_tokens']:.6f}")

    if busy_place in place_metrics:
        print(f"{busy_place} utilization       = {place_metrics[busy_place]['utilization_prob']:.6f}")
        print(f"{busy_place} mean tokens       = {place_metrics[busy_place]['mean_tokens']:.6f}")

    return {
        "arrival_throughput": balance["T0"],
        "drop_throughput": balance["T2"],
        "failure_throughput": balance["T9"],
        "service_throughput_t1_only": balance["T1_only"],
        "service_throughput_merged": balance["MERGED_service"],
        "service_throughput_total": balance["T1_total"],
        "availability": availability,
        "p_fail": p_fail,
        "queue_utilization": place_metrics.get(queue_place, {}).get("utilization_prob", None),
        "queue_mean_tokens": place_metrics.get(queue_place, {}).get("mean_tokens", None),
        "busy_utilization": place_metrics.get(busy_place, {}).get("utilization_prob", None),
        "busy_mean_tokens": place_metrics.get(busy_place, {}).get("mean_tokens", None),
    }


# =========================================================
# 7. 主程序示例
# =========================================================
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    rg_filename = os.path.join(script_dir, "local_NotLatest.rg")

    # T1 替换为 Weibull（你原来叫 T3，这里按当前网络是 T1）
    weibull_settings = (0.004007, 3.6)

    solver = solve_smp_from_rg(
        rg_filename,
        weibull_settings,
        service_trans_name="T1"
    )

    results = summarize_system_metrics(
        solver,
        rg_filename,
        queue_place="P0",
        busy_place="P2",
        fail_places=("P7",)
    )