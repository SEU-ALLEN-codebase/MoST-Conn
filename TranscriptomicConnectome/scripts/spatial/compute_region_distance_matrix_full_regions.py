#!/usr/bin/env python
"""Calculate symmetric mean nearest distances for regions in a connectomics CSV: d_sym(A, B) = 0.5
* (mean over B of nearest distance to A + mean over A of nearest distance to B). Directions have
equal weight; region shape and volume may still affect distances. Each region includes its own
voxels and all descendant labels.
"""

import sys
import os
import time

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

# Add project root to sys.path for file_io and other imports.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PYLIB_ROOT = os.path.abspath(os.path.join(_HERE, '..', 'pylib-main'))
if _PYLIB_ROOT not in sys.path:
    sys.path.insert(0, _PYLIB_ROOT)

from file_io import load_image
from anatomy.anatomy_core import parse_ana_tree


# Configuration.
CONFIG = {
    # Connectomics CSV path; header and first column contain acronyms.
    'csv': '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/connectivity/connectivity_bilateral_sum_filtered_1_185x185.csv',
 
    # Annotation-mask NRRD path.
    'mask': None,  # None selects anatomy_config.MASK_CCF25_FILE.
 
    # Voxel spacing in um, (Z, Y, X), matching numpy array shape.
    'spacing': (25, 25, 25),
 
    # Output path; None infers <CSV directory>/spatial_distance_full_regions_<N>x<N>.csv.
    'output': '/home/csy/TranscriptomicConnectome/data/matrix/Zhuang-ABCA/spatial/spatial_distance_full_regions_185x185.csv',
}

# Helper functions.

def build_region_voxel_mask(mask, region_ids):
    """Combine multiple region IDs into one binary mask. For a parent acronym, include voxels of
    all descendants.
    """
    merged = np.zeros(mask.shape, dtype=bool)
    for rid in region_ids:
        merged |= (mask == rid)
    return merged

# Core distance calculation.

def compute_pairwise_distances(
    mask_path,
    region_acronyms,
    spacing=(25, 25, 25),
):
    """Compute an N x N symmetric mean nearest-distance matrix in mm: d_sym(A, B) = 0.5 * (mean
    over B of nearest distance to A + mean over A of nearest distance to B). Parameters:
    mask_path, annotation NRRD such as annotation_25.nrrd; region_acronyms, connectomics CSV
    labels; spacing, voxel spacing in um ordered (Z, Y, X). Returns dist_df, acronym-indexed
    distances in mm, and missing, (acronym, failure reason) tuples.
    """
    spacing = tuple(spacing)

    # Step 1: load annotation mask.
    print(f"[1/4] 正在加载掩码: {mask_path}")
    t0 = time.time()
    mask = load_image(mask_path)
    # Remove a leading singleton dimension potentially introduced by SimpleITK.
    if mask.ndim == 4:
        mask = mask[0]
    print(f"      mask shape = {mask.shape}, 唯一标签数 = {len(np.unique(mask))} "
          f"({time.time() - t0:.1f}s)")

    # Collect region IDs actually present in the mask.
    mask_region_ids = set(np.unique(mask))

    # Step 2: resolve acronyms to binary voxel masks.
    print(f"[2/4] 正在解析 {len(region_acronyms)} 个 acronym 到体素...")
    # Reuse anatomy_core.parse_ana_tree with acronym keys.
    ana_dict = parse_ana_tree(keyname='name')

    region_binary_masks = {}   # Acronym -> 3D binary array.
    missing = []

    for acro in region_acronyms:
        # Case A: acronym absent from Allen tree.
        if acro not in ana_dict:
            missing.append((acro, 'not_in_tree'))
            continue

        reg_info = ana_dict[acro]
        region_id = reg_info['id']
        descendants = reg_info['orig_ids']  # Region ID and all descendant IDs.

        # Full region = own label plus descendant labels at all levels.
        # Presence of an ID in the atlas does not imply a leaf region.
        # orig_ids includes self; explicitly add region_id to ensure inclusion.
        full_region_ids = set(descendants) | {region_id}
        valid_ids = sorted(full_region_ids & mask_region_ids)
        if not valid_ids:
            missing.append((acro, 'no_voxels_in_mask'))
            continue
        region_binary_masks[acro] = build_region_voxel_mask(mask, valid_ids)
        print(f"      {acro}: 合并 {len(valid_ids)} 个标签，"
              f"共 {int(region_binary_masks[acro].sum())} 个体素")

    print(f"      成功解析 {len(region_binary_masks)}/{len(region_acronyms)} 个区域；"
          f"{len(missing)} 个未能解析。")
    if missing:
        for acro, reason in missing[:10]:
            print(f"        - {acro}: {reason}")
        if len(missing) > 10:
            print(f"        ... 还有 {len(missing) - 10} 个")

    # Step 3: calculate and cache each region's EDT.
    # EDT = Euclidean Distance Transform
    # For region A, each EDT voxel is its distance to the nearest A voxel.
    # Pairwise queries then require indexing only, avoiding O(N^2) EDT calculations.
    print(f"[3/4] 正在对每个区域做 EDT ({len(region_binary_masks)} 个)...")
    acronym_list = [a for a in region_acronyms if a in region_binary_masks]
    n = len(acronym_list)

    edt_cache = {}
    for i, acro in enumerate(acronym_list):
        t1 = time.time()
        foreground = region_binary_masks[acro]
        # ~foreground treats A as background; EDT gives each voxel's distance to A.
        edt_cache[acro] = distance_transform_edt(~foreground, sampling=spacing)
        if (i + 1) % 20 == 0 or (i + 1) == n:
            print(f"      EDT {i+1}/{n}: {acro} "
                  f"(非零体素={foreground.sum()}, {time.time() - t1:.1f}s)")

    # Step 4: assemble symmetric mean distances.
    #
    # Core idea:
    # EDT_A[B voxels] gives N_B nearest distances from B to A.
    # mean(d_b_to_a) is the mean nearest distance from B voxels to A.
    # EDT_B[A voxels] gives N_A nearest distances from A to B.
    # mean(d_a_to_b) is the mean nearest distance from A voxels to B.
    # d_sym = 0.5 * (mean(d_b_to_a) + mean(d_a_to_b)); equal weights ensure symmetry.
    #
    # Use cached EDTs to calculate directional A->B means,
    # then exploit symmetry to fill the other half and diagonal, avoiding O(N^2/2) queries.
    print("[4/4] 正在组装两两对称平均距离矩阵...")
    dist_matrix_um = np.zeros((n, n), dtype=np.float64)

    for i, acro_a in enumerate(acronym_list):
        edt_a = edt_cache[acro_a]
        mask_a = region_binary_masks[acro_a]
        for j in range(i + 1, n):
            acro_b = acronym_list[j]
            mask_b = region_binary_masks[acro_b]

            # Average nearest distances from B voxels to A.
            mean_b_to_a = edt_a[mask_b].mean()
            # Average nearest distances from A voxels to B, reusing edt_cache[acro_b].
            mean_a_to_b = edt_cache[acro_b][mask_a].mean()

            # Symmetric average.
            d_sym = 0.5 * (mean_b_to_a + mean_a_to_b)
            dist_matrix_um[i, j] = d_sym
            dist_matrix_um[j, i] = d_sym  # Fill reciprocal entry by symmetry.

    # Convert um to mm.
    dist_matrix_mm = dist_matrix_um / 1000.0

    dist_df = pd.DataFrame(dist_matrix_mm, index=acronym_list, columns=acronym_list)
    nonzero = dist_df.values[dist_df.values > 0]
    print(f"      完成。Shape = {dist_df.shape}")
    if nonzero.size:
        print(f"      非零距离范围 = [{nonzero.min():.3f}, {nonzero.max():.3f}] mm")
    else:
        print("      无正距离：有效脑区不足两个，或脑区掩码相同。")

    return dist_df, missing

def main():
    # Infer default mask path.
    mask_path = CONFIG['mask']
    if mask_path is None:
        from anatomy.anatomy_config import MASK_CCF25_FILE
        mask_path = MASK_CCF25_FILE
 
    # Read CSV and extract acronyms.
    conn_df = pd.read_csv(CONFIG['csv'], index_col=0)
    region_acronyms = list(conn_df.index)
    print(f"已加载连接组学矩阵：{conn_df.shape[0]} 个脑区")
 
    # Calculate distance matrix.
    dist_df, missing = compute_pairwise_distances(
        mask_path=mask_path,
        region_acronyms=region_acronyms,
        spacing=tuple(CONFIG['spacing']),
    )
 
    # Infer output path.
    output = CONFIG['output']
    if output is None:
        out_dir = os.path.dirname(CONFIG['csv'])
        N = dist_df.shape[0]
        output = os.path.join(out_dir, f'spatial_distance_full_regions_{N}x{N}.csv')
 
    # Save results.
    dist_df.to_csv(output)
    print(f"\n距离矩阵已保存至:\n  {output}")
 
    # Write unresolved regions and reasons to a separate text file, if needed.
    if missing:
        missing_path = output.replace('.csv', '_missing.txt')
        with open(missing_path, 'w') as f:
            for acro, reason in missing:
                f.write(f"{acro}\t{reason}\n")
        print(f"未能解析的脑区已保存至:\n  {missing_path}")


if __name__ == '__main__':
    main()