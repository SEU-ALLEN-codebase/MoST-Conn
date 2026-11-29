### 对矩阵进行归一化 / 非线性变换 / 对角线处理的独立脚本 ###
### 支持选择性启用各操作，并将结果保存为新矩阵 ###

import os
import numpy as np
import pandas as pd

# ============================================================
# 1. Min-Max 归一化（支持反向）
# ============================================================
def normalize_to_01(matrix, inverse=False):
    """
    将矩阵 Min-Max 归一化到 [0, 1]

    Parameters:
    -----------
    matrix : pd.DataFrame
        原始矩阵
    inverse : bool
        是否反向归一化（原数值越大，归一化后越小）。
        适用于距离矩阵：距离越远 → 相似度越低。
        公式：(vmax - x) / (vmax - vmin)
    """
    values = matrix.values.astype(float)
    vmin = np.min(values)
    vmax = np.max(values)
    if vmax - vmin == 0:
        return pd.DataFrame(np.zeros_like(values), index=matrix.index, columns=matrix.columns)
    if inverse:
        result = (vmax - values) / (vmax - vmin)
    else:
        result = (values - vmin) / (vmax - vmin)
    return pd.DataFrame(result, index=matrix.index, columns=matrix.columns)

# ============================================================
# 2. 非线性变换
# ============================================================
def apply_transformation(matrix, method='fisher_z', power=2, threshold=0.3):
    """
    对矩阵应用非线性变换

    Parameters:
    -----------
    matrix : pd.DataFrame
        输入矩阵
    method : str
        变换方法：
        - 'fisher_z': Fisher z-transform (z = 0.5 * log((1+r)/(1-r)))
        - 'power':    取绝对值后进行幂次变换 |r|^power，保留符号
        - 'threshold':低于阈值的设为 0
        - 'combine':  先阈值过滤，再进行幂次变换
        - 'none':     不进行变换
    power : float
        幂次变换的指数（仅当 method='power' 或 'combine' 时有效）
    threshold : float
        阈值（仅当 method='threshold' 或 'combine' 时有效）

    Returns:
    --------
    pd.DataFrame
        变换后的矩阵
    """
    if method == 'none':
        return matrix

    result = matrix.copy()
    values = matrix.values

    if method == 'fisher_z':
        # Fisher z-transform，将 [-1,1] 映射到 (-∞, ∞)
        result = 0.5 * np.log((1 + matrix) / (1 - matrix))
        result = np.clip(result, -10, 10)

    elif method == 'power':
        sign = np.sign(values)
        result = sign * (np.abs(values) ** power)
        result = pd.DataFrame(result, index=matrix.index, columns=matrix.columns)

    elif method == 'threshold':
        result = matrix.copy()
        result[np.abs(values) < threshold] = 0

    elif method == 'combine':
        sign = np.sign(values)
        abs_vals = np.abs(values)
        abs_vals[abs_vals < threshold] = 0
        result = sign * (abs_vals ** power)
        result = pd.DataFrame(result, index=matrix.index, columns=matrix.columns)

    else:
        raise ValueError(f"Unknown method: {method}")

    return result

# ============================================================
# 3. 将对角线设为最大值 1.0
# ============================================================
def set_diagonal_max(matrix):
    """
    将矩阵对角线元素设为 1.0

    Parameters:
    -----------
    matrix : pd.DataFrame
        输入矩阵

    Returns:
    --------
    pd.DataFrame
        对角线为 1.0 的矩阵（在原对象上修改并返回）
    """
    np.fill_diagonal(matrix.values, 1.0)
    return matrix

# ============================================================
# 4. 统一处理入口（按照原脚本中的顺序依次执行）
# ============================================================
def process_matrix(matrix,
                   normalize=False, inverse_normalize=False,
                   transform_method='none', power=3, threshold=0.2,
                   set_diagonal=False):
    """
    按顺序对矩阵执行：归一化 → 非线性变换 → 对角线设置

    Parameters:
    -----------
    matrix : pd.DataFrame
        输入矩阵
    normalize : bool
        是否执行 Min-Max 归一化
    inverse_normalize : bool
        归一化时是否反向（仅当 normalize=True 时有效）
    transform_method : str
        非线性变换方法 ('fisher_z'/'power'/'threshold'/'combine'/'none')
    power : float
        幂次变换指数
    threshold : float
        阈值（用于 threshold / combine 方法）
    set_diagonal : bool
        是否将对角线设为 1.0

    Returns:
    --------
    pd.DataFrame
        处理后的矩阵
    """
    result = matrix.copy()

    if normalize:
        if inverse_normalize:
            print("[normalize]  执行反向 Min-Max 归一化（原数值越大 → 归一化后越小）")
        else:
            print("[normalize]  执行 Min-Max 归一化，映射到 [0, 1]")
        result = normalize_to_01(result, inverse=inverse_normalize)

    if transform_method != 'none':
        print(f"[transform]  执行非线性变换: {transform_method}  (power={power}, threshold={threshold})")
        result = apply_transformation(result, method=transform_method, power=power, threshold=threshold)

    if set_diagonal:
        print("[diagonal]   将对角线设为 1.0")
        result = set_diagonal_max(result)

    return result

# ============================================================
# 配置入口（直接修改下方参数即可）
# ============================================================
def main():
    # ====================== 在这里修改配置 ======================
    input_path  = '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv'
    output_path = '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv'

    # 归一化
    normalize          = True    # 是否进行 Min-Max 归一化
    inverse_normalize  = True    # 反向归一化（距离矩阵用 True）

    # 非线性变换: 'none' | 'fisher_z' | 'power' | 'threshold' | 'combine'
    transform_method   = 'none'
    power              = 3      # 幂次指数 (power/combine)
    threshold          = 0.2    # 阈值 (threshold/combine)

    # 对角线
    set_diagonal_max   = True    # 是否将对角线设为 1.0
    # ============================================================

    print(f"\n加载矩阵: {input_path}")
    matrix = pd.read_csv(input_path, index_col=0)
    print(f"  形状: {matrix.shape}, 范围: [{matrix.values.min():.4f}, {matrix.values.max():.4f}]")

    result = process_matrix(
        matrix,
        normalize=normalize,
        inverse_normalize=inverse_normalize,
        transform_method=transform_method,
        power=power,
        threshold=threshold,
        set_diagonal=set_diagonal_max,
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    result.to_csv(output_path)
    print(f"\n已保存矩阵: {output_path}")
    print(f"  形状: {result.shape}, 范围: [{result.values.min():.4f}, {result.values.max():.4f}]\n")

if __name__ == '__main__':
    main()