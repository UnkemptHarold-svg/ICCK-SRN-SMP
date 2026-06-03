import numpy as np
import mpmath
import csv
import sys
import os
import re


# ================= 1. RG 文件解析器 =================
def parse_rg_full(rg_filepath):
    """
    解析 RG 文件，返回状态数、变迁列表，以及所有变迁的原始速率字典
    """
    with open(rg_filepath, 'r') as f:
        content = f.read()

    if '_reachgraph' not in content:
        raise ValueError("未找到 _reachgraph 部分")

    try:
        graph_content = content.split('_reachgraph')[1].split('=')[1].strip()
    except IndexError:
        graph_content = content.split('_reachgraph')[1].strip()

    transitions = []  # List of (src, dst, name, rate)
    n_states = 0
    raw_rates = {}  # Map name -> rate (capture T0 etc.)

    blocks = graph_content.split(';')
    for block in blocks:
        parts = block.strip().split()
        if not parts: continue
        try:
            source = int(parts[0])
            n_states = max(n_states, source + 1)
            for part in parts[1:]:
                if part.count(':') >= 2:
                    seg = part.split(':')
                    target = int(seg[0])
                    name = seg[1]
                    rate = float(seg[2])

                    transitions.append((source, target, name, rate))
                    n_states = max(n_states, target + 1)

                    # 记录遇到的速率 (用于自动获取 T0)
                    if name not in raw_rates:
                        raw_rates[name] = rate
        except ValueError:
            continue

    return n_states, transitions, raw_rates


def get_places_from_rg(rg_file):
    with open(rg_file, 'r') as f:
        content = f.read()
    places = []
    if '_places' in content:
        p_str = content.split('_places')[1].split('_transitions')[0]
        for line in p_str.split('\n'):
            m = re.search(r'\d+:\s*(\w+);', line)
            if m: places.append(m.group(1))
    return places, content


# ================= 2. 混合 SMP 求解器 (解决刚性与内存问题) =================

def solve_smp_hybrid(n_states, transitions, weibull_config, custom_exp_rates):
    """
    混合求解器：
    - 对指数状态使用代数解
    - 对韦伯状态使用数值积分
    避免了全局大步长导致的内存溢出。
    """

    # 1. 构建状态的邻接表
    adj = [[] for _ in range(n_states)]
    for src, dst, name, rate in transitions:
        adj[src].append({'dst': dst, 'name': name, 'rate': rate})

    # 2. 初始化 P 矩阵 (嵌入链) 和 E 向量 (平均停留时间)
    P = np.zeros((n_states, n_states))
    E = np.zeros(n_states)

    # 3. 逐状态处理
    for i in range(n_states):
        out_trans = adj[i]
        if not out_trans:
            continue  # 吸收态 (Absorbing state)，保持 0

        # 检查是否有韦伯分布
        has_weibull = False
        weibull_params = None
        weibull_target = -1

        # 收集该状态所有出口的参数
        exp_rates_sum = 0.0
        exp_transitions = []  # (dst, rate)

        for tr in out_trans:
            name = tr['name']
            dst = tr['dst']

            # 判断是否被替换为 Weibull
            if name in weibull_config:
                has_weibull = True
                weibull_params = weibull_config[name]
                weibull_target = dst
            else:
                # 获取指数速率 (自定义 或 原始)
                r = custom_exp_rates.get(name, tr['rate'])
                exp_rates_sum += r
                exp_transitions.append((dst, r))

        # === 分支 A: 纯指数状态 (代数解，精确且快) ===
        if not has_weibull:
            if exp_rates_sum > 0:
                E[i] = 1.0 / exp_rates_sum
                for dst, r in exp_transitions:
                    P[i, dst] += r / exp_rates_sum
            continue

        # === 分支 B: 含韦伯分布状态 (数值积分) ===
        # 场景：一个 Weibull (T3) 竞争 n 个 Exponentials (T0, T_fail...)
        # 数学原理：
        # S_total(t) = S_weibull(t) * exp(-exp_rates_sum * t)
        # E[i] = integral(S_total(t))
        # P(Weibull) = integral(f_weibull(t) * exp(-exp_rates_sum * t) dt)
        # P(Exp_k) = (rate_k / exp_rates_sum) * (1 - P(Weibull))  <-- 竞争风险公式

        scale, shape = weibull_params

        # 积分参数：仅需覆盖 Weibull 的有效区间
        # Scale=0.001 时，积分到 0.005 就足够了，不需要管那个慢速的 T13
        # 动态步长：保证精度
        w_span = scale * 10.0
        w_steps = 50000  # 足够精细
        t_grid = np.linspace(0, w_span, w_steps)
        dt = t_grid[1] - t_grid[0]

        # 计算 Weibull 的 PDF 和 Reliability
        # f(t) = (k/lambda) * (t/lambda)^(k-1) * exp(-(t/lambda)^k)
        # S(t) = exp(-(t/lambda)^k)
        ts = t_grid
        safe_ts = np.maximum(ts, 1e-20)  # 避免 0 的幂
        term = (safe_ts / scale)
        S_weibull = np.exp(-np.power(term, shape))
        f_weibull = (shape / scale) * np.power(term, shape - 1) * S_weibull

        # 指数部分的 Reliability
        S_exp = np.exp(-exp_rates_sum * ts)

        # 1. 计算平均停留时间 E[i] = int(S_weibull * S_exp)
        S_total = S_weibull * S_exp
        E[i] = np.trapz(S_total, dx=dt)

        # 2. 计算 Weibull 变迁的概率 P_w = int(f_weibull * S_exp)
        integrand_w = f_weibull * S_exp
        prob_weibull = np.trapz(integrand_w, dx=dt)
        P[i, weibull_target] += prob_weibull

        # 3. 计算其他指数变迁的概率
        # 总的退出概率应为 1。剩下的概率 (1 - P_w) 分配给各个指数变迁
        prob_remain = max(0.0, 1.0 - prob_weibull)
        if exp_rates_sum > 0:
            for dst, r in exp_transitions:
                P[i, dst] += prob_remain * (r / exp_rates_sum)

    # 4. 求解线性方程组 pi = pi * P
    # 转换为 (P.T - I) * pi = 0
    A = P.T - np.eye(n_states)
    A[-1, :] = 1.0  # 归一化条件
    b = np.zeros(n_states)
    b[-1] = 1.0

    try:
        pi_dtmc = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        pi_dtmc = np.linalg.lstsq(A, b, rcond=None)[0]

    # 5. 转换为 SMP 稳态概率
    # pi_smp[i] = pi_dtmc[i] * E[i] / sum(...)
    pi_smp = pi_dtmc * E
    pi_smp = pi_smp / np.sum(pi_smp)

    return pi_smp


# ================= 3. 指标计算与修正 =================

def calculate_throughput_clamped(pi, places, content, input_place, dist_params, availability, arrival_rate):
    if input_place not in places: return 0.0
    target_idx = places.index(input_place)

    # Weibull 处理速率 mu
    scale, shape = dist_params
    mean_time = float(scale * mpmath.gamma(1 + 1 / shape))
    mu_rate = 1.0 / mean_time

    # 计算 P(Busy)
    active_prob = 0.0
    if '_reachset' in content:
        rs_str = content.split('_reachset')[1].split('_reachgraph')[0]
        for line in rs_str.split('\n'):
            parts = line.strip().split()
            if not parts or '_t' not in parts[0]: continue
            idx = int(parts[0].split('_')[0])
            if idx < len(pi):
                val = parts[1:][target_idx]
                if val not in [':', '0']: active_prob += pi[idx]

    raw_tp = active_prob * mu_rate

    # 物理限制：不能超过 T0 * Availability
    physical_limit = arrival_rate * availability
    final_tp = min(raw_tp, physical_limit)

    # 如果误差过大，提示一下
    if raw_tp > physical_limit * 1.05:
        print(f" [校正] 计算值 {raw_tp:.2f} > 物理极限 {physical_limit:.2f}", end="")

    return final_tp


def calculate_availability(pi, places, content):
    fail_places = ['Pn_fail', 'Pd_fail', 'Pl_down']
    fail_indices = [places.index(fp) for fp in fail_places if fp in places]
    fail_prob = 0.0

    if '_reachset' in content:
        rs_str = content.split('_reachset')[1].split('_reachgraph')[0]
        for line in rs_str.split('\n'):
            parts = line.strip().split()
            if not parts or '_t' not in parts[0]: continue
            idx = int(parts[0].split('_')[0])
            if idx < len(pi):
                tokens = parts[1:]
                for f_idx in fail_indices:
                    if f_idx < len(tokens) and tokens[f_idx] not in [':', '0']:
                        fail_prob += pi[idx];
                        break
    return 1.0 - fail_prob


# ================= 4. 主程序 =================

if __name__ == "__main__":
    rg_filename = r"C:\Spnp-Gui\offload_NotLatest.rg"
    if not os.path.exists(rg_filename):
        rg_filename = r"C:\Spnp-Gui\offload_NotLatest.rg"

    output_file = "sensitivity_weibull_0.001.csv"

    print(f"=== 开始高精度混合求解 (Scale=0.001) ===")

    # 1. 自动解析 RG 文件和 T0
    n_states, transitions, raw_rates = parse_rg_full(rg_filename)
    places, content = get_places_from_rg(rg_filename)

    # 自动获取 T0 速率
    t0_rate = raw_rates.get('T0', 30.0)  # 如果没找到默认30
    print(f"RG File: {rg_filename}")
    print(f"检测到 T0 (Arrival) 速率: {t0_rate}")

    # 2. 设置变化的 Scale 参数
    # 0.001 到 0.011, 步长 0.002
    scale_values = np.arange(0.001, 0.012, 0.002)
    fixed_shape = 1.5

    print(f"Scale Values: {scale_values}")
    print("-" * 60)

    results = []

    for scale in scale_values:
        print(f"Computing Scale={scale:.4f}...", end=" ", flush=True)

        weibull_conf = {'T3': (scale, fixed_shape)}
        # 不再需要 custom_exp_rates 覆盖 T0，因为 parse_rg_full 已经读到了
        # 但如果想强制改其他指数速率，可以在这里传
        custom_rates = {}

        # 调用混合求解器
        pi = solve_smp_hybrid(n_states, transitions, weibull_conf, custom_rates)

        if pi is not None:
            av = calculate_availability(pi, places, content)

            tp = calculate_throughput_clamped(
                pi, places, content,
                "Pn_busy", (scale, fixed_shape),
                av, t0_rate
            )

            results.append({
                "Weibull_Scale": round(scale, 4),
                "Availability": av,
                "Throughput_T3": tp
            })
            print(f" Done. Av={av:.4f}, Tp={tp:.4f}")
        else:
            print("Failed.")

    if results:
        with open(output_file, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=results[0].keys())
            w.writeheader();
            w.writerows(results)
        print(f"\n✅ 成功保存: {output_file}")