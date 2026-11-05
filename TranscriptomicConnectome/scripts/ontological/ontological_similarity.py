import sys
import os
import numpy as np
import pandas as pd
from collections import Counter

# 将 pylib-main 加入 Python 路径，以便导入 anatomy 模块
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pylib-main'))

from anatomy.anatomy_core import parse_ana_tree
from anatomy.anatomy_config import BSTRUCTS13


def find_bstruct13(region_id, ana_dict, bstructs13=BSTRUCTS13):
    """
    找到给定脑区在 Allen CCFv3 层级树中所属的 BSTRUCTS13 大类。

    规则：从该节点向上遍历祖先路径，返回第一个出现在 BSTRUCTS13 中的节点名。
    若找不到则返回 'Unknown'。

    参数:
        region_id (int): 脑区 ID
        ana_dict (dict): parse_ana_tree(keyname='id') 返回的字典
        bstructs13 (dict): BSTRUCTS13 字典，键为 id，值为大类缩写

    返回:
        str: 所属的 BSTRUCTS13 大类缩写；若未找到返回 'Unknown'
    """
    # 构造 id -> 名字 的反向映射
    id_to_bstruct = {rid: name for rid, name in bstructs13.items()}

    if region_id not in ana_dict:
        return 'Unknown'

    info = ana_dict[region_id]
    # 先看自身是否就是一个 BSTRUCTS13 根节点
    if region_id in id_to_bstruct:
        return id_to_bstruct[region_id]

    # 向上遍历祖先路径（structure_id_path），寻找第一个匹配的 BSTRUCTS13 id
    path = info.get('structure_id_path', [])
    for anc_id in reversed(path):
        if anc_id in id_to_bstruct:
            return id_to_bstruct[anc_id]

    return 'Unknown'


def find_lca(region_id_a, region_id_b, ana_dict):
    """
    找到两个脑区在 Allen CCFv3 层级树中的最近共同祖先（Lowest Common Ancestor）。

    规则：取两条祖先路径的交集，返回其中深度最大（最靠近叶子）的节点缩写。
    若存在多个同深度节点，返回 acronym 字典中排序最靠前的那个。

    参数:
        region_id_a (int): 第一个脑区的 ID
        region_id_b (int): 第二个脑区的 ID
        ana_dict (dict): parse_ana_tree(keyname='id') 返回的字典

    返回:
        str: 最近共同祖先的缩写；若找不到返回 'Unknown'
    """
    if region_id_a not in ana_dict or region_id_b not in ana_dict:
        return 'Unknown'

    path_a = ana_dict[region_id_a].get('structure_id_path', [])
    path_b = ana_dict[region_id_b].get('structure_id_path', [])

    set_b = set(path_b)
    common_ancestors = [aid for aid in path_a if aid in set_b]

    if not common_ancestors:
        return 'Unknown'

    # 取深度最大的祖先（即交集在 path_a 中出现的最后一个）
    lca_id = common_ancestors[-1]
    lca_info = ana_dict.get(lca_id, {})
    lca_acro = lca_info.get('acronym')
    return lca_acro if lca_acro is not None else str(lca_id)


def tree_distance(region_id_a, region_id_b, ana_dict=None):
    """
    基于 Allen CCFv3 层级树计算两个脑区的最短路径距离（拓扑距离）。

    原理：两个节点在树上的最短路径 =
        len(path_a) + len(path_b) - 2 * len(公共祖先集合)

    参数:
        region_id_a (int): 第一个脑区的 ID (如 688 = CTX)
        region_id_b (int): 第二个脑区的 ID (如 512 = CB)
        ana_dict (dict, optional): 脑区字典 (通过 parse_ana_tree() 解析得到)。
                                   若为 None，则自动加载。

    返回:
        int: 最短路径长度（拓扑距离）。若两区域完全不连通，返回 inf。
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')

    if region_id_a not in ana_dict:
        raise KeyError(f"Region ID {region_id_a} not found in the anatomy tree.")
    if region_id_b not in ana_dict:
        raise KeyError(f"Region ID {region_id_b} not found in the anatomy tree.")

    # 获取从根到目标节点的祖先路径
    path_a = set(ana_dict[region_id_a]['structure_id_path'])
    path_b = set(ana_dict[region_id_b]['structure_id_path'])

    # 最近共同祖先集合
    common = path_a & path_b

    # 最短路径 = 两个路径长度之和 - 2 * 公共祖先数
    distance = len(path_a) + len(path_b) - 2 * len(common)

    return distance


def tree_similarity(region_id_a, region_id_b, ana_dict=None):
    """
    基于 Allen CCFv3 层级树计算两个脑区的拓扑相似性。

    定义：
        similarity = dist_to_root_A + dist_to_root_B - tree_distance(A, B)

    其中：
        dist_to_root_A = len(structure_id_path of A)  （根节点到 A 的深度）
        dist_to_root_B = len(structure_id_path of B)  （根节点到 B 的深度）
        tree_distance(A, B) = 树上 A 到 B 的最短路径

    化简后：similarity = 2 * depth(LCA(A, B))
    即：两个节点的最近共同祖先（LCA）越深，拓扑相似性越高（值越大）。

    参数:
        region_id_a (int): 第一个脑区的 ID
        region_id_b (int): 第二个脑区的 ID
        ana_dict (dict, optional): 脑区字典。若为 None，则自动加载。

    返回:
        int: 拓扑相似性值（非负数）。值越大表示相似度越高。
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')

    if region_id_a not in ana_dict:
        raise KeyError(f"Region ID {region_id_a} not found in the anatomy tree.")
    if region_id_b not in ana_dict:
        raise KeyError(f"Region ID {region_id_b} not found in the anatomy tree.")

    # 节点到根节点的距离（即祖先路径长度）
    dist_to_root_a = len(ana_dict[region_id_a]['structure_id_path'])
    dist_to_root_b = len(ana_dict[region_id_b]['structure_id_path'])

    # 节点间拓扑距离
    d = tree_distance(region_id_a, region_id_b, ana_dict)

    # 拓扑相似性 = dist_to_root_a + dist_to_root_b - tree_distance
    similarity = dist_to_root_a + dist_to_root_b - d

    return similarity


def build_similarity_matrix(region_ids, ana_dict=None):
    """
    批量计算一组脑区两两之间的拓扑相似性矩阵。

    参数:
        region_ids (list of int): 脑区 ID 列表
        ana_dict (dict, optional): 脑区字典。若为 None，则自动加载。

    返回:
        np.ndarray: 形状为 (n, n) 的相似性矩阵
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')

    n = len(region_ids)
    sim_matrix = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        for j in range(i + 1, n):
            s = tree_similarity(region_ids[i], region_ids[j], ana_dict)
            sim_matrix[i, j] = s
            sim_matrix[j, i] = s

    return sim_matrix


def compute_tree_similarity_from_conn_csv(conn_csv_path, ana_dict=None, output_path=None):
    """
    从一个脑区×脑区的连接矩阵 CSV 中读取出现的脑区缩写，
    将其映射到 Allen CCFv3 ID，计算两两之间的拓扑相似性矩阵并输出。
 
    输入: conn_csv_path  形如 connectivity_bilateral_sum_filtered_1_185x185.csv
                         （第一行=列名=脑区缩写，第一列=index=同样的缩写）
    输出: pd.DataFrame   行列索引均为脑区缩写，数值为 tree_similarity
                         （若 output_path 不为 None，同时写入 CSV）
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')
 
    # 构造 acronym -> id 映射
    acro_to_id = {}
    for rid, info in ana_dict.items():
        acro = info.get('acronym')
        if acro:
            acro_to_id[acro] = rid
 
    # 读取连接矩阵 CSV（index_col=0：第一列是脑区缩写）
    df_conn = pd.read_csv(conn_csv_path, index_col=0)
    acros = list(df_conn.columns)
 
    # 过滤：只保留在 Allen 字典中能找到的缩写
    valid_acros = [a for a in acros if a in acro_to_id]
    missing = [a for a in acros if a not in acro_to_id]
    if missing:
        print(f"[WARNING] 以下 {len(missing)} 个缩写未在 Allen CCFv3 中找到，已跳过: {missing[:10]}{'...' if len(missing) > 10 else ''}")
    print(f"连接矩阵中脑区数: {len(acros)}  →  有效映射到 Allen ID: {len(valid_acros)}")
 
    region_ids = [acro_to_id[a] for a in valid_acros]
 
    # 复用已有函数计算相似性矩阵
    print("正在计算 pairwise tree_similarity...")
    sim_array = build_similarity_matrix(region_ids, ana_dict)
 
    # 以缩写为行列索引包装成 DataFrame
    sim_df = pd.DataFrame(sim_array, index=valid_acros, columns=valid_acros)
 
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        sim_df.to_csv(output_path)
        print(f"已保存拓扑相似性矩阵到: {output_path}")
 
    return sim_df


#适用于above_threshold_connectivity_points_no_diagonal.csv
def filter_intersecting_pairs_by_tree_similarity_1(csv_path_1, csv_path_2, min_similarity,
                                                  ana_dict=None, output_path=None):
    """
    从两个 CSV 文件中筛选共同存在的脑区对，并保留 tree_similarity >= min_similarity 的 pair。

    流程:
        1) 读取两个 CSV (Row, Column, Value)；
        2) 构造有序 pair 集合，取交集（两个文件都出现的 pair）；
        3) 将 pair 中的缩写映射到 Allen CCFv3 id，计算 tree_similarity；
        4) 保留 tree_similarity >= min_similarity 的 pair，输出 DataFrame。

    参数:
        csv_path_1 (str): 第一个 CSV 路径 (e.g. above_threshold_connectivity_points.csv)
        csv_path_2 (str): 第二个 CSV 路径 (e.g. above_threshold_correlation_points.csv)
        min_similarity (int): tree_similarity 阈值（保留 >= 该值的 pair，相似性为非负数，值越大相似度越高）
        ana_dict (dict, optional): 脑区字典。若为 None，则自动加载。
        output_path (str, optional): 若提供，则将结果写入该 CSV。

    返回:
        pd.DataFrame: 筛选后的结果，包含列 [Row, Row_bstruct13, Column, Column_bstruct13,
                       lca, tree_similarity, connectivity_value, correlation_value]
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')

    # 构造 acronym -> id 映射，以及 acronym -> BSTRUCTS13 大类映射
    acro_to_id = {}
    acro_to_bstruct = {}
    for rid, info in ana_dict.items():
        acro = info.get('acronym')
        if acro:
            acro_to_id[acro] = rid
            acro_to_bstruct[acro] = find_bstruct13(rid, ana_dict, BSTRUCTS13)

    # 读取两个 CSV
    df1 = pd.read_csv(csv_path_1)
    df2 = pd.read_csv(csv_path_2)

    # 构造 (较小缩写, 较大缩写) 的有序 pair 集合
    def make_pair_set(df):
        pairs = set()
        for _, row in df.iterrows():
            a, b = str(row['Row']), str(row['Column'])
            key = (a, b)
            pairs.add(key)
        return pairs

    pairs_1 = make_pair_set(df1)
    pairs_2 = make_pair_set(df2)
    common_pairs = pairs_1 & pairs_2

    print(f"CSV1 ({os.path.basename(csv_path_1)}) 共 {len(pairs_1)} 个 pair")
    print(f"CSV2 ({os.path.basename(csv_path_2)}) 共 {len(pairs_2)} 个 pair")
    print(f"交集 pair 数: {len(common_pairs)}")

    # 建立 pair -> Value 的索引（两个方向都存）
    def build_value_index(df):
        idx = {}
        for _, row in df.iterrows():
            a, b = str(row['Row']), str(row['Column'])
            key = (a, b)
            idx[key] = float(row['Value'])
        return idx

    val1_idx = build_value_index(df1)
    val2_idx = build_value_index(df2)

    # 计算 tree_similarity、lca 并筛选
    results = []
    skipped = 0
    for pair in common_pairs:
        a_acro, b_acro = pair
        if a_acro not in acro_to_id or b_acro not in acro_to_id:
            skipped += 1
            continue
        rid_a = acro_to_id[a_acro]
        rid_b = acro_to_id[b_acro]
        s = tree_similarity(rid_a, rid_b, ana_dict)
        if s >= min_similarity:
            lca_acro = find_lca(rid_a, rid_b, ana_dict)
            results.append({
                'Row': a_acro,
                'Row_bstruct13': acro_to_bstruct.get(a_acro, 'Unknown'),
                'Column': b_acro,
                'Column_bstruct13': acro_to_bstruct.get(b_acro, 'Unknown'),
                'lca': lca_acro,
                'tree_similarity': s,
                'connectivity_value': val1_idx.get(pair, np.nan),
                'correlation_value': val2_idx.get(pair, np.nan),
            })

    if skipped > 0:
        print(f"跳过 {skipped} 个 pair（缩写未在 Allen 字典中找到）")

    result_df = pd.DataFrame(results, columns=[
        'Row', 'Row_bstruct13', 'Column', 'Column_bstruct13',
        'lca', 'tree_similarity', 'connectivity_value', 'correlation_value'
    ])

    total_ordered = len(result_df)
    # 统计无序脑区对：使用 frozenset 把 (A,B) 和 (B,A) 视为同一对
    unordered_counter = Counter()
    for _, row in result_df.iterrows():
        pair_key = tuple(sorted([str(row['Row']), str(row['Column'])]))
        unordered_counter[pair_key] += 1
    total_unordered = len(unordered_counter)

    print(f"tree_similarity >= {min_similarity} 的有序 pair 数: {total_ordered}")
    print(f"tree_similarity >= {min_similarity} 的无序脑区对总数 (A,B 与 B,A 合并): {total_unordered}")
    if total_ordered > 0 and total_unordered > 0:
        reciprocal = sum(1 for cnt in unordered_counter.values() if cnt > 1)
        print(f"  其中互为反向的双向配对数 (同时出现 A-B 与 B-A): {reciprocal}")
        print(f"  被合并的冗余有序对数: {total_ordered - total_unordered}")

    if not result_df.empty:
        print("\n前 10 条结果:")
        print(result_df.head(10).to_string(index=False))

    if output_path is not None:
        result_df.to_csv(output_path, index=False)
        print(f"\n已保存到: {output_path}")

    return result_df



#适用于below_threshold_connectivity_pairs_no_diagonal.csv
def filter_intersecting_pairs_by_tree_similarity_2(csv_connectivity, csv_correlation,
                                               min_similarity, ana_dict=None, output_path=None):
    """
    从 两个 CSV 中筛选共同存在的脑区对，并保留 tree_similarity >= min_similarity 的 pair。
    #或从两个 CSV 中筛选共同存在的脑区对，并保留 tree_similarity < min_similarity 的 pair。

    输入:
        csv_connectivity: 格式为 [RegionA, RegionB, A_to_B, B_to_A] 的 CSV（有向连接）
        csv_correlation:   格式为 [Row, Column, Value] 的 CSV（相关系数）

    流程:
        1) 读取两个 CSV；
        2) 用 frozenset 构造无序 pair 集合，取交集；
        3) 将 pair 中的缩写映射到 Allen CCFv3 id，计算 tree_similarity；
        4) 保留 tree_similarity >= min_similarity 的 pair，输出 DataFrame。
           #或保留 tree_similarity < min_similarity 的 pair，输出 DataFrame。

    参数:
        csv_connectivity (str): 连接矩阵 CSV 路径
        csv_correlation (str): 相关系数 CSV 路径
        min_similarity (int): tree_similarity 阈值（保留 >= 该值的 pair，相似性为非负数，值越大相似度越高）
        ana_dict (dict, optional): 脑区字典。若为 None，则自动加载。
        output_path (str, optional): 若提供，则将结果写入该 CSV。

    返回:
        pd.DataFrame: 包含 [RegionA, RegionA_bstruct13, RegionB, RegionB_bstruct13,
                       A_to_B_connectivity, B_to_A_connectivity, correlation_value,
                       tree_distance, lca]
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')

    # 构造 acronym -> id 映射，以及 acronym -> BSTRUCTS13 大类映射
    acro_to_id = {}
    acro_to_bstruct = {}
    for rid, info in ana_dict.items():
        acro = info.get('acronym')
        if acro:
            acro_to_id[acro] = rid
            acro_to_bstruct[acro] = find_bstruct13(rid, ana_dict, BSTRUCTS13)

    # 读取两个 CSV
    df_conn = pd.read_csv(csv_connectivity)
    df_corr = pd.read_csv(csv_correlation)

    # 构造无序 pair 集合（用 frozenset，使 A-B 与 B-A 视为同一对）
    def make_unordered_pair_set(df, col_a, col_b):
        pairs = set()
        for _, row in df.iterrows():
            a, b = str(row[col_a]), str(row[col_b])
            key = frozenset([a, b])
            pairs.add(key)
        return pairs

    conn_pairs = make_unordered_pair_set(df_conn, 'RegionA', 'RegionB')
    corr_pairs = make_unordered_pair_set(df_corr, 'Row', 'Column')
    common_pairs = conn_pairs & corr_pairs

    print(f"Connectivity CSV 共 {len(conn_pairs)} 个无序 pair")
    print(f"Correlation CSV   共 {len(corr_pairs)} 个无序 pair")
    print(f"交集无序 pair 数: {len(common_pairs)}")

    # 建立 pair -> value 的双向索引
    # connectivity: RegionA/RegionB 双向
    def build_conn_value_index(df):
        idx = {}
        for _, row in df.iterrows():
            a, b = str(row['RegionA']), str(row['RegionB'])
            idx[(a, b)] = float(row['A_to_B'])
            idx[(b, a)] = float(row['B_to_A'])
        return idx

    # correlation: Row/Column 双向
    def build_corr_value_index(df):
        idx = {}
        for _, row in df.iterrows():
            a, b = str(row['Row']), str(row['Column'])
            val = float(row['Value'])
            idx[(a, b)] = val
            idx[(b, a)] = val
        return idx

    conn_idx = build_conn_value_index(df_conn)
    corr_idx = build_corr_value_index(df_corr)

    # 计算 tree_similarity、lca 并筛选
    results = []
    skipped = 0
    for pair in common_pairs:
        a_acro, b_acro = list(pair)
        if a_acro not in acro_to_id or b_acro not in acro_to_id:
            skipped += 1
            continue
        rid_a = acro_to_id[a_acro]
        rid_b = acro_to_id[b_acro]
        s = tree_similarity(rid_a, rid_b, ana_dict)
        #if s >= min_similarity:
        if s < min_similarity:
            lca_acro = find_lca(rid_a, rid_b, ana_dict)
            # 按字典序排序 RegionA < RegionB
            if a_acro > b_acro:
                a_acro, b_acro = b_acro, a_acro
            results.append({
                'RegionA': a_acro,
                'RegionA_bstruct13': acro_to_bstruct.get(a_acro, 'Unknown'),
                'RegionB': b_acro,
                'RegionB_bstruct13': acro_to_bstruct.get(b_acro, 'Unknown'),
                'A_to_B_connectivity': conn_idx.get((a_acro, b_acro), np.nan),
                'B_to_A_connectivity': conn_idx.get((b_acro, a_acro), np.nan),
                'correlation_value': corr_idx.get(
                    (a_acro, b_acro),
                    corr_idx.get((b_acro, a_acro), np.nan)
                ),
                'tree_similarity': s,
                'lca': lca_acro,
            })

    if skipped > 0:
        print(f"跳过 {skipped} 个 pair（缩写未在 Allen 字典中找到）")

    result_df = pd.DataFrame(results, columns=[
        'RegionA', 'RegionA_bstruct13',
        'RegionB', 'RegionB_bstruct13',
        'A_to_B_connectivity', 'B_to_A_connectivity',
        'correlation_value', 'tree_similarity', 'lca',
    ])

    # 按 tree_similarity 升序排序
    result_df = result_df.sort_values('tree_similarity').reset_index(drop=True)

    #print(f"\ntree_similarity >= {min_similarity} 的无序 pair 数: {len(result_df)}")
    print(f"\ntree_similarity < {min_similarity} 的无序 pair 数: {len(result_df)}")

    if not result_df.empty:
        print("\n前 10 条结果:")
        print(result_df.head(10).to_string(index=False))

    if output_path is not None:
        result_df.to_csv(output_path, index=False)
        print(f"\n已保存到: {output_path}")

    return result_df


if __name__ == '__main__':
    # ========== 取两个 CSV 的交集脑区对，并按 tree_similarity 筛选 ==========
    csv_connectivity = '/home/csy/TranscriptomicConnectome/data/selected_pairs_or_regions/below_threshold_connectivity_pairs_no_diagonal.csv'
    csv_correlation   = '/home/csy/TranscriptomicConnectome/data/selected_pairs_or_regions/above_threshold_correlation_points.csv'

    # 可在此调整阈值：similarity 为非负数，值越大表示相似度越高
    MIN_SIMILARITY = 10

    output_csv = f'/home/csy/TranscriptomicConnectome/data/intersecting_pairs_(5)_tree_sim_lt_{MIN_SIMILARITY}.csv'

    print("正在加载 Allen CCFv3 层级树...")
    ana_dict = parse_ana_tree(keyname='id')
    print(f"共加载 {len(ana_dict)} 个脑区\n")

    df_result = filter_intersecting_pairs_by_tree_similarity_2(
        csv_connectivity,
        csv_correlation,
        min_similarity=MIN_SIMILARITY,
        ana_dict=ana_dict,
        output_path=output_csv,
    )

    # ========== 计算连接矩阵中所有脑区的拓扑相似性矩阵 ==========
    conn_matrix_csv = '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity_bilateral_sum_filtered_1_185x185.csv'
    similarity_matrix_output = '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/topological_similarity_185x185.csv'

    print("\n" + "=" * 60)
    print("计算连接矩阵中 185 个脑区的拓扑相似性矩阵")
    print("=" * 60)

    sim_df = compute_tree_similarity_from_conn_csv(
        conn_matrix_csv,
        ana_dict=ana_dict,
        output_path=similarity_matrix_output,
    )
    print(f"矩阵形状: {sim_df.shape}")
    print(f"对角线示例（自身相似度）:\n{sim_df.head(3).head(3).to_string()}")