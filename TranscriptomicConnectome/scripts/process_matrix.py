# Standalone matrix normalization, nonlinear transformation and diagonal processing.
# Enable operations selectively and save a new matrix.

import os
import numpy as np
import pandas as pd

# ============================================================
# 1. Min-max normalization with optional inversion.
# ============================================================
def normalize_to_01(matrix, inverse=False):
    """Min-max normalize to [0, 1]. Parameters: matrix, original DataFrame; inverse, reverse
    scaling so larger originals give smaller values. For distance-to-similarity conversion use
    (vmax - x) / (vmax - vmin).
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
# 2. Nonlinear transformation.
# ============================================================
def apply_transformation(matrix, method='fisher_z', power=2, threshold=0.3):
    """Transform a matrix nonlinearly. Parameters: matrix, input DataFrame; method: fisher_z uses z
    = 0.5 * log((1+r)/(1-r)), power raises absolute values and preserves signs, threshold sets
    values below cutoff to zero, combine thresholds then powers, none leaves values unchanged;
    power, exponent for power/combine; threshold, cutoff for threshold/combine. Returns
    transformed DataFrame.
    """
    if method == 'none':
        return matrix

    result = matrix.copy()
    values = matrix.values

    if method == 'fisher_z':
        # Fisher z-transform maps [-1, 1] to (-infinity, infinity).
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
# 3. Set diagonal entries to the maximum, 1.0.
# ============================================================
def set_diagonal_max(matrix):
    """Set diagonal entries of matrix (pd.DataFrame) to 1.0; modify in place and return the same
    DataFrame.
    """
    np.fill_diagonal(matrix.values, 1.0)
    return matrix

# ============================================================
# 4. Unified processing in the original operation order.
# ============================================================
def process_matrix(matrix,
                   normalize=False, inverse_normalize=False,
                   transform_method='none', power=3, threshold=0.2,
                   set_diagonal=False):
    """Process in order: normalization, nonlinear transformation, diagonal assignment. Parameters:
    matrix; normalize, enable min-max scaling; inverse_normalize, invert when normalize=True;
    transform_method, fisher_z/power/threshold/combine/none; power, exponent; threshold,
    threshold/combine cutoff; set_diagonal, set diagonal to 1.0. Return processed DataFrame.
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
# Configure by editing parameters below.
# ============================================================
def main():
    # Edit configuration here.
    input_path  = '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv'
    output_path = '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_closeness_full_regions_185x185_inverse_normalized_diagonalmax.csv'

    # Normalization.
    normalize          = True    # Enable min-max normalization.
    inverse_normalize  = True    # Inverse normalization: True for distances.

    # Transformation: 'none', 'fisher_z', 'power', 'threshold' or 'combine'.
    transform_method   = 'none'
    power              = 3      # Exponent for power/combine.
    threshold          = 0.2    # Cutoff for threshold/combine.

    # Diagonal.
    set_diagonal_max   = True    # Set diagonal to 1.0.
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