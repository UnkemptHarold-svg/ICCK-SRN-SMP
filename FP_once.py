import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import mpmath
from blending import Blending
import utils
import re

# 引入上面的解析函数 (假设你在同一个文件或import进来)
from my_parser import parse_rg_structure, print_state_meanings, parse_rg_file


# ================= 1. 定义分布生成器 =================
# 注意：blending.py 内部使用 mpmath 进行积分，所以 lambda 最好兼容 mpmath

def make_exponential_cdf(rate):
    """
    生成兼容 Numpy(数组) 和 mpmath(标量) 的指数分布 CDF
    """

    def cdf(t):
        # 1. 如果输入是 Numpy 数组或列表 -> 使用 Numpy 计算 (用于 blending.py 的绘图/DTMC步骤)
        if isinstance(t, (np.ndarray, list)):
            return 1.0 - np.exp(-float(rate) * np.array(t))

        # 2. 如果输入是 mpmath.mpf 或普通数字 -> 使用 mpmath 计算 (用于 utils.py 的高精度积分)
        else:
            return mpmath.mpf(1.0) - mpmath.exp(-mpmath.mpf(rate) * t)

    return cdf


def make_weibull_cdf(scale, shape):
    """
    生成兼容 Numpy(数组) 和 mpmath(标量) 的韦伯分布 CDF
    """

    def cdf(t):
        # 1. Numpy 模式
        if isinstance(t, (np.ndarray, list)):
            t_arr = np.array(t)
            # 防止 0 除或负数幂的警告，虽然数学上 t>=0
            return 1.0 - np.exp(-np.power(t_arr / float(scale), float(shape)))

        # 2. mpmath 模式
        else:
            return mpmath.mpf(1.0) - mpmath.exp(-mpmath.power(t / mpmath.mpf(scale), mpmath.mpf(shape)))

    return cdf


def make_deterministic_cdf(delay):
    """生成确定性分布 (狄拉克) CDF: F(t) = 1 if t >= delay else 0"""
    # blending.py 可能对这种不连续函数积分会有困难，建议用极窄的正态或爱尔朗拟合，
    # 或者如果 delay 很小，且作为瞬时变迁处理，通常在 RG 生成阶段就已经消除了。
    # 这里仅作示意。
    return lambda t: mpmath.mpf(1.0) if t >= delay else mpmath.mpf(0.0)


# ================= 2. 主流程 =================


def load_markings(rg_file):
    with open(rg_file, "r") as f:
        content = f.read()

    # places
    p_section = content.split('_places')[1].split('_transitions')[0]
    places = []
    for line in p_section.split('\n'):
        m = re.search(r'\d+:\s*(\w+);', line)
        if m: places.append(m.group(1))

    # reachset -> markings[state][place_idx] = token(int) or 0
    rs_section = content.split('_reachset')[1].split('_reachgraph')[0]
    markings = {}
    for line in rs_section.split('\n'):
        line=line.strip()
        if not line or line.startswith('#'):
            continue
        parts=line.split()
        if '_t' not in parts[0]:
            continue
        s=int(parts[0].split('_')[0])
        tokens=parts[1:]
        vec=[0]*len(places)
        for i,t in enumerate(tokens[:len(places)]):
            if t != ':' and t != '0':
                try: vec[i]=int(t)
                except: vec[i]=1
        markings[s]=vec
    return places, markings

def solve_smp_from_rg(rg_file, weibull_params):
    print(f"--- 正在解析 {rg_file} ---")
    n_states, rg_transitions = parse_rg_structure(rg_file)
    print(f"发现 {n_states} 个状态, {len(rg_transitions)} 条变迁路径")

    func_matrix = [[0] * n_states for _ in range(n_states)]
    replace_count = 0

    service_edges_info = find_edges_by_delta(
        rg_file,
        required_delta={"Pn_busy": -1, "Pn_idle": +1},
        must_have=["Pn_busy"]
    )

    service_edges_set = set((s, d) for (s, d, _, _) in service_edges_info)

    print(f"识别到 {len(service_edges_set)} 条 busy->idle 服务完成边")

    print("--- 正在构建分布矩阵 ---")
    places, markings = load_markings(rg_file)
    idx_busy = places.index("Pn_busy")
    idx_idle = places.index("Pn_idle")
    service_edges_set = set((s, d) for (s, d, _, _) in service_edges_info)
    scale, shape = weibull_params

    for src, dst, name, rate in rg_transitions:
        if (src, dst) in service_edges_set:
            cdf_func = make_weibull_cdf(scale, shape)
            replace_count += 1
        else:
            cdf_func = make_exponential_cdf(rate)

        if func_matrix[src][dst] == 0:
            func_matrix[src][dst] = cdf_func
        else:
            # 合并而不是覆盖
            func_matrix[src][dst] = combine_competing_cdfs(func_matrix[src][dst], cdf_func)

    print(f"构建完成。共替换了 {replace_count} 条 busy->idle 服务完成边为 Weibull(scale={scale}, shape={shape}).")

    print("\n====== DEBUG: T13-related transitions ======")

    t13_edges = []
    for src, dst, name, rate in rg_transitions:  # <-- 这里改成 4 项解包
        if "T13" in name:
            t13_edges.append((src, dst, name, rate))
            print(f"T13 EDGE: src={src}, dst={dst}, name={repr(name)}, rate={rate}")

    print(f"Total T13-related edges: {len(t13_edges)}")
    print("===========================================\n")

    # === Blending 求解 ===
    w_scale, w_shape = weibull_params
    estimated_mean = w_scale * float(mpmath.gamma(1 + 1 / w_shape))

    run_timespan = max(estimated_mean * 50, estimated_mean * 10)  # 50倍均值（一般足够）
    run_steps = 100000

    print(f"--- 启动 SMP 求解 (TimeSpan={run_timespan}, Steps={run_steps}) ---")

    solver = Blending(
        stage_num=n_states,
        timespan=run_timespan,
        steps=run_steps,
        max_iter=1000,
        err_tol=1e-6
    )

    solver.add_stage_transitions(func_matrix)

    try:
        solver.state_indep_v2()
    except Exception as e:
        print(f"求解过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return None

    return solver, service_edges_info

def find_service_edges(rg_file):
    places, markings = load_markings(rg_file)
    idx_busy = places.index("Pn_busy")
    idx_idle = places.index("Pn_idle")

    _, transitions = parse_rg_structure(rg_file)
    edges = []

    for src, dst, name, rate in transitions:
        if (
            markings[src][idx_busy] > 0 and
            markings[dst][idx_idle] > 0 and
            markings[dst][idx_busy] == 0
        ):
            edges.append((src, dst))

    return list(set(edges))

def find_edges_by_delta(rg_file, required_delta, must_have=None):
    """
    required_delta: dict {place_name: delta_int}
      例如 {"Pn_busy": -1, "Pn_idle": +1}
    must_have: list[str]，可选，要求 src_state 这些 place token>0（加强语义）
    """
    n_states, transitions = parse_rg_structure(rg_file)
    places, markings = load_markings(rg_file)
    idx = {p:i for i,p in enumerate(places)}

    req = {idx[p]: d for p,d in required_delta.items()}
    must = [idx[p] for p in (must_have or [])]

    edges = []
    for src, dst, name, rate in transitions:
        ms = markings[src]
        md = markings[dst]

        # must_have 条件（可选）
        ok = True
        for pi in must:
            if ms[pi] <= 0:
                ok = False
                break
        if not ok:
            continue

        # 差分
        delta = [md[k] - ms[k] for k in range(len(places))]

        # 必须满足 required_delta
        for k, d in req.items():
            if delta[k] != d:
                ok = False
                break
        if not ok:
            continue

        # 其余 place 不允许变化（非常关键）
        for k in range(len(places)):
            if k not in req and delta[k] != 0:
                ok = False
                break
        if not ok:
            continue

        edges.append((src, dst, name, rate))

    # 去重
    uniq = []
    seen = set()
    for e in edges:
        if (e[0], e[1]) not in seen:
            uniq.append(e)
            seen.add((e[0], e[1]))
    return uniq

def combine_competing_cdfs(cdf_a, cdf_b):
    """
    竞争合并：F_eq(t)=1-(1-Fa(t))*(1-Fb(t))
    适用于“同一 src->dst 多条计时变迁”的等效化
    """
    def cdf_eq(t):
        Fa = cdf_a(t)
        Fb = cdf_b(t)

        # numpy 模式
        if isinstance(Fa, np.ndarray) or isinstance(Fb, np.ndarray):
            Fa = np.asarray(Fa, dtype=float)
            Fb = np.asarray(Fb, dtype=float)
            Fa = np.clip(Fa, 0.0, 1.0)
            Fb = np.clip(Fb, 0.0, 1.0)
            return 1.0 - (1.0 - Fa) * (1.0 - Fb)

        # mpmath 模式
        Fa = mpmath.mpf(Fa)
        Fb = mpmath.mpf(Fb)
        if Fa < 0: Fa = mpmath.mpf('0')
        if Fa > 1: Fa = mpmath.mpf('1')
        if Fb < 0: Fb = mpmath.mpf('0')
        if Fb > 1: Fb = mpmath.mpf('1')
        return mpmath.mpf(1) - (mpmath.mpf(1) - Fa) * (mpmath.mpf(1) - Fb)

    return cdf_eq


def calculate_throughput_from_edges(solver, edges, label="service"):
    """
    edges: list[tuple[int,int]]，每个元素是 (src_state, dst_state)
    """
    pi = np.asarray(solver._equilibrium, dtype=float)
    mean_k = np.asarray(solver._mean_k, dtype=float)
    P = np.asarray(solver._P, dtype=float)

    thr = 0.0
    for i, j in edges:
        if mean_k[i] > 0:
            thr += (pi[i] / mean_k[i]) * P[i, j]

    print(f"==> {label} 稳态吞吐率: {thr:.6f} (jobs/time unit)")
    return thr

def calculate_availability_fast(pi, rg_file, fail_places=('Pn_fail','Pl_down','Pd_fail')):
    Q, place_to_states, place_names, n_states = parse_rg_file(rg_file)
    pi = np.asarray(pi, dtype=float)

    print("DEBUG fail_places:", fail_places)
    for p in fail_places:
        print(f"DEBUG {p}: count =", len(place_to_states.get(p, [])))

    fail_states = set()
    for p in fail_places:
        if p in place_to_states:
            fail_states |= set(place_to_states[p])

    print("DEBUG fail_states size =", len(fail_states))
    # 为了避免 set 无序导致你难以复现，排序一下
    fail_idx = sorted(fail_states)

    p_fail = float(np.sum(pi[fail_idx])) if fail_idx else 0.0
    av = 1.0 - p_fail

    print(f"故障状态总概率 P(Fail): {p_fail:.12f}")
    print(f"==> 系统可用性 Availability: {av:.12f}")

    return av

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


def calculate_place_metrics(pi, rg_file, place_names=("Pn_wait", "Pn_idle", "Pn_busy")):
    places, markings = load_markings(rg_file)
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

        print(f"{place}:")
        print(f"  P({place} > 0)       = {util_prob:.6f}")
        print(f"  E[tokens in {place}) = {mean_tokens:.6f}")

    return results


def find_merged_service_edges_fp(rg_file):
    """
    识别 FP 模型中的 MERGED 型服务完成边：

    语义：
      T1 完成后，如果 Pn_wait 中还有任务，会被立即变迁补位，
      所以在 RG 中显示成 MERGED。

    条件：
      - name == "MERGED"
      - src: Pn_wait > 0 且 Pn_busy > 0
      - dst: Pn_wait = src.Pn_wait - 1
             Pn_busy = src.Pn_busy
    """
    places, markings = load_markings(rg_file)
    idx_wait = places.index("Pn_wait")
    idx_busy = places.index("Pn_busy")

    _, transitions = parse_rg_structure(rg_file)

    edges = []
    for src, dst, name, rate in transitions:
        if name != "MERGED":
            continue

        ms = markings[src]
        md = markings[dst]

        if ms[idx_wait] > 0 and ms[idx_busy] > 0:
            if md[idx_wait] == ms[idx_wait] - 1 and md[idx_busy] == ms[idx_busy]:
                edges.append((src, dst, name, rate))

    uniq = []
    seen = set()
    for e in edges:
        key = (e[0], e[1])
        if key not in seen:
            uniq.append(e)
            seen.add(key)

    return uniq


def summarize_system_metrics_offload_model(solver, rg_file):
    """
    适用于你当前描述的模型：

        T0 -> 分流
             -> T17 (卸载)
             -> T15 (不卸载)

        T17 -> T2 (丢弃)
             -> T3 (处理完成)
             -> T7 (失败)

    place:
        Pn_wait : queue
        Pn_idle : idle
        Pn_busy : busy
    """
    pi = np.asarray(solver._equilibrium, dtype=float)

    # 1) 各主要吞吐
    x_T0  = calculate_transition_throughput_by_name(solver, rg_file, "T0")
    x_T15 = calculate_transition_throughput_by_name(solver, rg_file, "T15")
    x_T17 = calculate_transition_throughput_by_name(solver, rg_file, "T17")
    x_T2  = calculate_transition_throughput_by_name(solver, rg_file, "T2")
    x_T3  = calculate_transition_throughput_by_name(solver, rg_file, "T3")
    x_T7  = calculate_transition_throughput_by_name(solver, rg_file, "T7")

    # 2) 可用性
    availability = calculate_availability_fast(
        pi,
        rg_file,
        fail_places=('Pn_fail', 'Pl_down', 'Pd_fail')
    )
    p_fail = 1.0 - availability

    # 3) queue / idle / busy 指标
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
    fail_ratio_total = x_T7 / x_T0 if x_T0 > 0 else np.nan

    drop_ratio_offload = x_T2 / x_T17 if x_T17 > 0 else np.nan
    success_ratio_offload = x_T3 / x_T17 if x_T17 > 0 else np.nan
    fail_ratio_offload = x_T7 / x_T17 if x_T17 > 0 else np.nan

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
    print(f"fail_ratio_total              = {fail_ratio_total:.6f}")

    print(f"drop_ratio_offload            = {drop_ratio_offload:.6f}")
    print(f"success_ratio_offload         = {success_ratio_offload:.6f}")
    print(f"fail_ratio_offload            = {fail_ratio_offload:.6f}")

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
        "fail_ratio_total": fail_ratio_total,

        "drop_ratio_offload": drop_ratio_offload,
        "success_ratio_offload": success_ratio_offload,
        "fail_ratio_offload": fail_ratio_offload,

        "balance_split_diff": balance_split_diff,
        "balance_offload_diff": balance_offload_diff,
    }

# ================= 4. 执行示例 =================

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    rg_filename = os.path.join(script_dir, "offload_NotLatest.rg")

    weibull_settings = (0.001002, 3.6)

    # ✅ 关键：解包返回值
    solver, service_edges_info = solve_smp_from_rg(
        rg_filename,
        weibull_settings
    )
    if solver is None:
        exit(1)

    pi_smp = solver._equilibrium

    # 可选：先看一下服务边
    print("service edges count =", len(service_edges_info))
    print("sample service edges =", service_edges_info[:10])

    # 最终统一输出
    results = summarize_system_metrics_offload_model(
        solver,
        rg_filename
    )
