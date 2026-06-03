# 将此代码放在您的脚本中运行，查看输出
from my_parser import parse_rg_structure  # 假设您的解析函数在 test_FP.py 中

rg_filename = "offload_NotLatest.rg"  # 注意双反斜杠

try:
    print(f"--- 正在检查 {rg_filename} 中的变迁名称 ---")
    _, transitions = parse_rg_structure(rg_filename)

    # 提取所有不重复的变迁名
    all_names = set([t[2] for t in transitions])

    print(f"文件中包含的变迁名称有: {all_names}")

    if "T3" in all_names:
        print("✅ 找到了 'T3'，请检查代码中的逻辑是否被意外跳过。")
    else:
        print("❌ 未找到 'T3'。请使用上面打印出来的名称列表中的正确名字。")

except Exception as e:
    print(f"读取文件出错: {e}")