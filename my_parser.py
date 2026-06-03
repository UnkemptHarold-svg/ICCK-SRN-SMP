"""
Functions to parse .rg file to extract CTMC infinitesimal generator and place-state mappings.
"""

import numpy as np
import re


def parse_rg_file(rg_filepath: str):
    """
    Parse the .rg file to extract both the infinitesimal generator matrix Q
    and the place-to-states dictionary.

    The function extracts information from two main sections:
    1. _reachset: Contains state markings (which places have tokens in each state)
    2. _reachgraph: Contains transition rates between states

    Parameters:
    -----------
    rg_filepath : str
        Path to the .rg file containing the reachability graph

    Returns:
    --------
    Q : np.ndarray
        The infinitesimal generator matrix (n_states x n_states)
    place_to_states : dict
        Dictionary where keys are place names and values are lists of state indices where that place has at least one token
    place_names : list
        List of place names in order
    n_states : int
        Number of states in the reachability graph
    """
    with open(rg_filepath, 'r') as f:
        lines = f.readlines()

    # Find section boundaries
    places_start = None
    reachset_start = None
    reachgraph_start = None

    for i, line in enumerate(lines):
        if '_places' in line and '=' in line:
            places_start = i + 1
        if '_reachset' in line and '=' in line:
            reachset_start = i + 1
        if '_reachgraph' in line and '=' in line:
            reachgraph_start = i + 1

    if places_start is None or reachset_start is None or reachgraph_start is None:
        raise ValueError("Could not find required sections (_places, _reachset, _reachgraph) in the file")

    # ========== Parse place names ==========
    place_names = []
    for i in range(places_start, len(lines)):
        line = lines[i].strip()
        if line.startswith('_') or not line:
            break
        # Format: "0: place_name;"
        match = re.match(r'\d+:\s*(\w+);?', line)
        if match:
            place_names.append(match.group(1))

    n_places = len(place_names)
    print(f"Found {n_places} places: {place_names}")

    # ========== Parse reachability set (state markings) ==========
    place_to_states = {name: [] for name in place_names}
    n_states = 0

    for i in range(reachset_start, len(lines)):
        line = lines[i].strip()

        # Stop when reaching _reachgraph section
        if line.startswith('_reachgraph'):
            break

        # Skip comments and empty lines
        if not line or line.startswith('#'):
            continue

        # Parse state marking
        # Format: "0_t        1        :        1        :        1        :        :"
        parts = line.split()

        if not parts:
            continue

        # First part is state identifier (e.g., "0_t")
        state_id_str = parts[0]
        if '_t' in state_id_str:
            state_id = int(state_id_str.split('_')[0])
            n_states = max(n_states, state_id + 1)

            # Remaining parts are tokens in places (number means tokens, : means no token)
            tokens = parts[1:]

            # Match tokens with places
            for place_idx, token in enumerate(tokens):
                if place_idx < n_places:
                    # Check if there's a token (any number, usually "1")
                    if token != ':' and token.strip():
                        try:
                            token_count = int(token)
                            if token_count > 0:
                                place_to_states[place_names[place_idx]].append(state_id)
                        except ValueError:
                            pass

    # ========== Parse reachability graph (transition rates) ==========
    # Initialize the generator matrix with zeros
    Q = np.zeros((n_states, n_states))

    current_state = None

    for i in range(reachgraph_start, len(lines)):
        line = lines[i].strip()

        # Stop if we reach end of file or another section
        if not line:
            continue

        # Remove trailing semicolon
        line = line.rstrip(';')

        # Split by whitespace
        parts = line.split()

        if not parts:
            continue

        # Check if first part is a state index (integer without colon)
        if ':' not in parts[0]:
            try:
                current_state = int(parts[0])
                parts = parts[1:]  # Remove state index from parts
            except ValueError:
                pass

        # Parse transitions for current state
        # Format: dest_state:transition_name:rate
        if current_state is not None:
            for part in parts:
                # Count colons to identify transition entries
                if part.count(':') == 2:
                    components = part.split(':')
                    dest_state = int(components[0])
                    # transition_name = components[1]  # Not needed for Q matrix
                    rate = float(components[2])
                    Q[current_state, dest_state] = rate

    # Set diagonal elements (negative sum of outgoing rates)
    for i in range(n_states):
        Q[i, i] = -np.sum(Q[i, :])

    return Q, place_to_states, place_names, n_states


def filter_states_by_conditions(place_to_states, n_states, conditions):
    """
    Filter states based on conditions about which places have tokens.

    Supports nested conditions for complex logic with recursive evaluation.

    Format:
    -------
    {
        'operator': 'AND' or 'OR',
        'conditions': [
            {'operator': 'OR', 'places': ['place1', 'place2']},
            {'operator': 'AND', 'places': ['place3', 'place4']},
            {'places': ['place5']}  # operator defaults to 'AND' if not specified
        ]
    }

    Parameters:
    -----------
    place_to_states : dict
        Dictionary mapping place names to lists of state indices
    n_states : int
        Total number of states
    conditions : dict
        Conditions specification with nested structure

    Returns:
    --------
    filtered_states : list

    Examples:
    ---------
    # States where both n_up_p AND l_up_p have tokens
    filter_states_by_conditions(place_to_states, n_states,
        {'operator': 'AND', 'places': ['n_up_p', 'l_up_p']})

    # Complex: (n_up_p OR n_fail_p) AND d_idle
    filter_states_by_conditions(place_to_states, n_states,
        {'operator': 'AND', 'conditions': [
            {'operator': 'OR', 'places': ['n_up_p', 'n_fail_p']},
            {'places': ['d_idle']}
        ]})
    """

    # Recursive evaluation for nested conditions
    if 'conditions' in conditions:
        operator = conditions.get('operator', 'AND').upper()
        sub_results = []

        for sub_cond in conditions['conditions']:
            sub_states = filter_states_by_conditions(place_to_states, n_states, sub_cond)
            sub_results.append(set(sub_states))

        if operator == 'AND':
            result_set = set.intersection(*sub_results) if sub_results else set()
        elif operator == 'OR':
            result_set = set.union(*sub_results) if sub_results else set()
        else:
            raise ValueError(f"Unknown operator: {operator}. Use 'AND' or 'OR'")

        return sorted(list(result_set))

    # Handle leaf nodes with places
    if 'places' in conditions:
        operator = conditions.get('operator', 'AND').upper()
        place_names = conditions['places']

        # Get state sets for each place
        state_sets = []
        for place_name in place_names:
            if place_name not in place_to_states:
                raise ValueError(f"Place '{place_name}' not found in place_to_states dictionary")
            state_sets.append(set(place_to_states[place_name]))

        # Apply operator
        if operator == 'AND':
            result_set = set.intersection(*state_sets) if state_sets else set()
        elif operator == 'OR':
            result_set = set.union(*state_sets) if state_sets else set()
        else:
            raise ValueError(f"Unknown operator: {operator}. Use 'AND' or 'OR'")

        return sorted(list(result_set))

    raise ValueError("Invalid conditions format. Must contain 'places' or 'conditions' key")


def sum_state_probabilities(state_probs, filtered_states):
    """
    Sum probabilities for a filtered set of states.

    Parameters:
    -----------
    state_probs : np.ndarray
        Probability distribution over states (1D array of length n_states)
    filtered_states : list
        List of state indices to sum

    Returns:
    --------
    total_prob : float
        Sum of probabilities for the filtered states
    """
    return np.sum(state_probs[filtered_states])


def compute_conditional_probability(state_probs, place_to_states, n_states, conditions):
    """
    Compute steady-state probability for states satisfying given conditions.

    Parameters:
    -----------
    state_probs : np.ndarray
        Steady-state probability distribution, shape (n_states,)
    place_to_states : dict
        Dictionary mapping place names to state indices
    n_states : int
        Total number of states
    conditions : dict
        Conditions specification

    Returns:
    --------
    total_prob : float
        Sum of steady-state probabilities for states satisfying conditions
    filtered_states : list
        List of state indices that satisfy the conditions

    Example:
    --------
    # Get steady-state probability that drone is idle
    prob_idle, states = compute_conditional_probability(
        state_probs, place_to_states, n_states, {'places': ['d_idle']})
    """
    filtered_states = filter_states_by_conditions(place_to_states, n_states, conditions)

    if len(filtered_states) == 0:
        return 0.0, filtered_states

    # Sum probabilities across filtered states
    total_prob = sum_state_probabilities(state_probs, filtered_states)

    return total_prob, filtered_states


def compute_transient_conditional_probability(state_probs, timepoints, place_to_states, n_states, conditions):
    """
    Compute transient conditional probabilities for states satisfying given conditions.

    Parameters:
    -----------
    state_probs : np.ndarray
        Transient probability distributions, shape (n_timepoints, n_states)
        Each row represents the probability distribution at a specific time point
    timepoints : np.ndarray or list
        Time points corresponding to each row in state_probs
    place_to_states : dict
        Dictionary mapping place names to state indices
    n_states : int
        Total number of states
    conditions : dict
        Conditions specification (same format as compute_conditional_probability)

    Returns:
    --------
    transient_probs : np.ndarray
        Array of conditional probabilities at each time point, shape (n_timepoints,)
        Each element is the sum of probabilities for states satisfying conditions at that time

    Example:
    --------
    # Get transient probability that drone is idle at each time point
    g_t = compute_transient_conditional_probability(
        X, T, place_to_states, n_states, {'places': ['d_idle']})
    """
    # Filter states once (the condition doesn't change over time)
    filtered_states = filter_states_by_conditions(place_to_states, n_states, conditions)

    if len(filtered_states) == 0:
        return np.zeros(len(timepoints))

    # For each time point, sum probabilities across filtered states
    transient_probs = np.zeros(len(timepoints))
    for t_idx in range(len(timepoints)):
        transient_probs[t_idx] = sum_state_probabilities(state_probs[t_idx, :], filtered_states)

    return transient_probs


def parse_rg_structure(rg_filepath):
    """
    鲁棒解析 .rg 文件，支持跨行变迁定义。
    返回:
    1. n_states: 状态总数
    2. transitions: 列表，每个元素是 (source_idx, target_idx, trans_name, original_rate)
    """
    with open(rg_filepath, 'r') as f:
        content = f.read()

    # 1. 定位 _reachgraph 部分
    if '_reachgraph' not in content:
        raise ValueError("未找到 _reachgraph 部分")

    # 截取 _reachgraph = ... 之后的内容
    graph_content = content.split('_reachgraph')[1].split('=')[1].strip()

    transitions = []
    n_states = 0

    # 2. 按分号分割，每一块对应一个源状态的所有变迁
    # 例如: "0 4:T13:0.25 ... ;" 是一个块
    blocks = graph_content.split(';')

    for block in blocks:
        block = block.strip()
        if not block: continue

        # 将换行符转换为空格，把多行合并为一行处理
        # 这样 "1 ... \n 2:T7... \n 5:T0..." 就会变成单行字符串
        parts = block.split()

        if not parts: continue

        # 第一部分必须是源状态索引
        try:
            source = int(parts[0])
            n_states = max(n_states, source + 1)
        except ValueError:
            continue

        # 后续部分是变迁信息: target:name:rate
        for part in parts[1:]:
            # 过滤掉非变迁定义的杂项（如果有的话）
            if part.count(':') >= 2:
                seg = part.split(':')
                try:
                    target = int(seg[0])
                    name = seg[1]
                    rate = float(seg[2])

                    transitions.append((source, target, name, rate))
                    n_states = max(n_states, target + 1)
                except (ValueError, IndexError):
                    pass  # 忽略格式错误的片段

    return n_states, transitions

def print_state_meanings(rg_file, pi_vector):
    """
    解析 RG 文件的 _reachset 并结合稳态概率输出含义
    """
    print(f"\n=== 详细状态解析 ({rg_file}) ===")

    # 1. 读取 Places 名称
    with open(rg_file, 'r') as f:
        content = f.read()

    # 提取 _places 部分
    places = []
    if '_places' in content:
        p_section = content.split('_places')[1].split('_transitions')[0]
        for line in p_section.split('\n'):
            match = re.search(r'\d+:\s*(\w+);', line)
            if match:
                places.append(match.group(1))

    print(f"检测到 {len(places)} 个库所: {places}")

    # 2. 提取 _reachset 部分
    if '_reachset' not in content:
        print("未找到 _reachset")
        return

    rs_section = content.split('_reachset')[1].split('_reachgraph')[0]

    print("\n{:<6} {:<10} {:<40}".format("State", "Prob", "Active Places (Marking)"))
    print("-" * 60)

    for line in rs_section.split('\n'):
        line = line.strip()
        if not line or line.startswith('#'): continue

        # 解析行: "0_t  1  :  :  1 ..."
        parts = line.split()
        if not parts or '_t' not in parts[0]: continue

        try:
            state_idx = int(parts[0].split('_')[0])

            # 只有当 state_idx 在 pi_vector 范围内时才打印
            if state_idx < len(pi_vector):
                # 解析 Marking (跳过第一个元素 state_id)
                marking_str = []
                tokens = parts[1:]

                for i, token in enumerate(tokens):
                    if i >= len(places): break
                    # 如果不是冒号，说明有 token
                    if token != ':' and token != '0':
                        count = token if token != '1' else ""  # 如果是1就不显示数字，否则显示(n)
                        marking_str.append(f"{places[i]}{f'({count})' if count else ''}")

                prob = pi_vector[state_idx]
                # 只有概率大于 1% 的状态才高亮显示，方便查看
                mark_txt = ", ".join(marking_str)
                print(f"{state_idx:<6} {prob:.6f}   {mark_txt}")

        except Exception as e:
            continue

# ================= 使用方法 =================
# 在您计算完 pi 之后调用:
# print_state_meanings("C:\\Spnp-Gui\\offload_NotLatest.rg", pi_smp)