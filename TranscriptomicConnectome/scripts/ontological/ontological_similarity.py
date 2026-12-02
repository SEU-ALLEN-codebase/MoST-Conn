import sys
import os
import numpy as np
import pandas as pd
from collections import Counter

# Add pylib-main to Python's path to import anatomy.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pylib-main'))

from anatomy.anatomy_core import parse_ana_tree
from anatomy.anatomy_config import BSTRUCTS13


def find_bstruct13(region_id, ana_dict, bstructs13=BSTRUCTS13):
    """Find a region's BSTRUCTS13 category in the Allen CCFv3 tree. Traverse ancestors upward to
    the first BSTRUCTS13 match or return 'Unknown'. Parameters: region_id (int); ana_dict, from
    parse_ana_tree(keyname='id'); bstructs13, ID-to-category dictionary. Returns category
    acronym or 'Unknown'.
    """
    # Construct reverse ID-to-name mapping.
    id_to_bstruct = {rid: name for rid, name in bstructs13.items()}

    if region_id not in ana_dict:
        return 'Unknown'

    info = ana_dict[region_id]
    # First check if the region itself is a BSTRUCTS13 root.
    if region_id in id_to_bstruct:
        return id_to_bstruct[region_id]

    # Traverse structure_id_path upward to the first matching BSTRUCTS13 ID.
    path = info.get('structure_id_path', [])
    for anc_id in reversed(path):
        if anc_id in id_to_bstruct:
            return id_to_bstruct[anc_id]

    return 'Unknown'


def find_lca(region_id_a, region_id_b, ana_dict):
    """Find the lowest common ancestor of two Allen CCFv3 regions. Intersect ancestor paths and
    return the deepest node's acronym; break equal-depth ties by acronym-dictionary order.
    Parameters: region_id_a, region_id_b (int); ana_dict from parse_ana_tree(keyname='id').
    Returns acronym or 'Unknown'.
    """
    if region_id_a not in ana_dict or region_id_b not in ana_dict:
        return 'Unknown'

    path_a = ana_dict[region_id_a].get('structure_id_path', [])
    path_b = ana_dict[region_id_b].get('structure_id_path', [])

    set_b = set(path_b)
    common_ancestors = [aid for aid in path_a if aid in set_b]

    if not common_ancestors:
        return 'Unknown'

    # Use the deepest ancestor, the last common entry in path_a.
    lca_id = common_ancestors[-1]
    lca_info = ana_dict.get(lca_id, {})
    lca_acro = lca_info.get('acronym')
    return lca_acro if lca_acro is not None else str(lca_id)


def tree_distance(region_id_a, region_id_b, ana_dict=None):
    """Calculate tree shortest-path distance: len(path_a) + len(path_b) - 2 * len(common
    ancestors). Parameters: region_id_a, e.g. 688 (CTX); region_id_b, e.g. 512 (CB); optional
    ana_dict, loaded if None. Returns integer distance or infinity for disconnected regions.
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')

    if region_id_a not in ana_dict:
        raise KeyError(f"Region ID {region_id_a} not found in the anatomy tree.")
    if region_id_b not in ana_dict:
        raise KeyError(f"Region ID {region_id_b} not found in the anatomy tree.")

    # Get the root-to-target ancestor path.
    path_a = set(ana_dict[region_id_a]['structure_id_path'])
    path_b = set(ana_dict[region_id_b]['structure_id_path'])

    # Common ancestor set.
    common = path_a & path_b

    # Shortest path = sum of path lengths - 2 * shared ancestor count.
    distance = len(path_a) + len(path_b) - 2 * len(common)

    return distance


def tree_similarity(region_id_a, region_id_b, ana_dict=None):
    """Calculate Allen CCFv3 topological similarity: dist_to_root_A + dist_to_root_B -
    tree_distance(A, B). Root distances are structure_id_path lengths; tree_distance is the
    shortest path. This simplifies to 2 * depth(LCA(A, B)); deeper shared ancestry gives greater
    similarity. Parameters: region_id_a, region_id_b (int); optional ana_dict, loaded if None.
    Returns nonnegative similarity.
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')

    if region_id_a not in ana_dict:
        raise KeyError(f"Region ID {region_id_a} not found in the anatomy tree.")
    if region_id_b not in ana_dict:
        raise KeyError(f"Region ID {region_id_b} not found in the anatomy tree.")

    # Root distance, measured by ancestor-path length.
    dist_to_root_a = len(ana_dict[region_id_a]['structure_id_path'])
    dist_to_root_b = len(ana_dict[region_id_b]['structure_id_path'])

    # Topological distance between nodes.
    d = tree_distance(region_id_a, region_id_b, ana_dict)

    # Similarity = dist_to_root_a + dist_to_root_b - tree_distance.
    similarity = dist_to_root_a + dist_to_root_b - d

    return similarity


def build_similarity_matrix(region_ids, ana_dict=None):
    """Compute pairwise topological similarities for region_ids (list of int). Optional ana_dict is
    loaded if None. Returns an (n, n) numpy array.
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
    """Read acronyms from a region-by-region connectivity CSV, map to Allen CCFv3 IDs, and compute
    similarity. conn_csv_path has acronyms in its header and first column, e.g.
    connectivity_bilateral_sum_filtered_1_185x185.csv. Return a DataFrame indexed by acronyms
    containing tree_similarity; write CSV if output_path is supplied.
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')
 
    # Construct acronym-to-ID mapping.
    acro_to_id = {}
    for rid, info in ana_dict.items():
        acro = info.get('acronym')
        if acro:
            acro_to_id[acro] = rid
 
    # Read connectivity CSV with acronyms in the first column (index_col=0).
    df_conn = pd.read_csv(conn_csv_path, index_col=0)
    acros = list(df_conn.columns)
 
    # Retain only acronyms present in the Allen dictionary.
    valid_acros = [a for a in acros if a in acro_to_id]
    missing = [a for a in acros if a not in acro_to_id]
    if missing:
        print(f"[WARNING] 以下 {len(missing)} 个缩写未在 Allen CCFv3 中找到，已跳过: {missing[:10]}{'...' if len(missing) > 10 else ''}")
    print(f"连接矩阵中脑区数: {len(acros)}  →  有效映射到 Allen ID: {len(valid_acros)}")
 
    region_ids = [acro_to_id[a] for a in valid_acros]
 
    # Reuse the similarity-matrix function.
    print("正在计算 pairwise tree_similarity...")
    sim_array = build_similarity_matrix(region_ids, ana_dict)
 
    # Create a DataFrame with acronyms on both axes.
    sim_df = pd.DataFrame(sim_array, index=valid_acros, columns=valid_acros)
 
    if output_path is not None:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        sim_df.to_csv(output_path)
        print(f"已保存拓扑相似性矩阵到: {output_path}")
 
    return sim_df


# For above_threshold_connectivity_points_no_diagonal.csv.
def filter_intersecting_pairs_by_tree_similarity_1(csv_path_1, csv_path_2, min_similarity,
                                                  ana_dict=None, output_path=None):
    """Intersect pairs in two Row, Column, Value CSVs; map acronyms to Allen IDs, compute
    tree_similarity and retain values >= min_similarity. Parameters: csv_path_1, csv_path_2;
    min_similarity, nonnegative cutoff where higher means more similar; optional ana_dict,
    loaded if None; optional output_path for CSV. Return columns Row, Row_bstruct13, Column,
    Column_bstruct13, lca, tree_similarity, connectivity_value, correlation_value.
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')

    # Construct acronym-to-ID and acronym-to-BSTRUCTS13 mappings.
    acro_to_id = {}
    acro_to_bstruct = {}
    for rid, info in ana_dict.items():
        acro = info.get('acronym')
        if acro:
            acro_to_id[acro] = rid
            acro_to_bstruct[acro] = find_bstruct13(rid, ana_dict, BSTRUCTS13)

    # Read both CSVs.
    df1 = pd.read_csv(csv_path_1)
    df2 = pd.read_csv(csv_path_2)

    # Construct canonical pairs with the lexicographically smaller acronym first.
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

    # Index pair values in both directions.
    def build_value_index(df):
        idx = {}
        for _, row in df.iterrows():
            a, b = str(row['Row']), str(row['Column'])
            key = (a, b)
            idx[key] = float(row['Value'])
        return idx

    val1_idx = build_value_index(df1)
    val2_idx = build_value_index(df2)

    # Compute similarity and LCA, then filter.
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
    # Count unordered pairs using frozenset to merge (A, B) and (B, A).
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



# For below_threshold_connectivity_pairs_no_diagonal.csv.
def filter_intersecting_pairs_by_tree_similarity_2(csv_connectivity, csv_correlation,
                                               min_similarity, ana_dict=None, output_path=None):
    """Intersect connectivity and correlation pairs and retain tree_similarity >= min_similarity
    (alternatively < min_similarity). Inputs: connectivity columns RegionA, RegionB, A_to_B,
    B_to_A; correlation columns Row, Column, Value. Intersect frozenset pairs, map acronyms to
    Allen IDs, compute and filter similarity. Parameters: csv_connectivity, csv_correlation;
    min_similarity, nonnegative cutoff; optional ana_dict, loaded if None; optional output_path.
    Returns RegionA, RegionA_bstruct13, RegionB, RegionB_bstruct13, A_to_B_connectivity,
    B_to_A_connectivity, correlation_value, tree_distance, lca.
    """
    if ana_dict is None:
        ana_dict = parse_ana_tree(keyname='id')

    # Construct acronym-to-ID and acronym-to-BSTRUCTS13 mappings.
    acro_to_id = {}
    acro_to_bstruct = {}
    for rid, info in ana_dict.items():
        acro = info.get('acronym')
        if acro:
            acro_to_id[acro] = rid
            acro_to_bstruct[acro] = find_bstruct13(rid, ana_dict, BSTRUCTS13)

    # Read both CSVs.
    df_conn = pd.read_csv(csv_connectivity)
    df_corr = pd.read_csv(csv_correlation)

    # Use frozenset unordered pairs to merge A-B and B-A.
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

    # Build a bidirectional pair-to-value index.
    # Connectivity: index RegionA/RegionB in both directions.
    def build_conn_value_index(df):
        idx = {}
        for _, row in df.iterrows():
            a, b = str(row['RegionA']), str(row['RegionB'])
            idx[(a, b)] = float(row['A_to_B'])
            idx[(b, a)] = float(row['B_to_A'])
        return idx

    # Correlation: index Row/Column in both directions.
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

    # Compute similarity and LCA, then filter.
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
            # Sort lexicographically with RegionA < RegionB.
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

    # Sort ascending by tree_similarity.
    result_df = result_df.sort_values('tree_similarity').reset_index(drop=True)

    # print(f"Unordered pairs with tree_similarity >= {min_similarity}: {len(result_df)}")
    print(f"\ntree_similarity < {min_similarity} 的无序 pair 数: {len(result_df)}")

    if not result_df.empty:
        print("\n前 10 条结果:")
        print(result_df.head(10).to_string(index=False))

    if output_path is not None:
        result_df.to_csv(output_path, index=False)
        print(f"\n已保存到: {output_path}")

    return result_df


if __name__ == '__main__':
    # Intersect pairs from two CSVs and filter by tree_similarity.
    csv_connectivity = '/home/csy/TranscriptomicConnectome/data/selected_pairs_or_regions/below_threshold_connectivity_pairs_no_diagonal.csv'
    csv_correlation   = '/home/csy/TranscriptomicConnectome/data/selected_pairs_or_regions/above_threshold_correlation_points.csv'

    # Adjust the threshold here; larger nonnegative similarity means greater similarity.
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

    # Compute topological similarity for all connectivity regions.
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