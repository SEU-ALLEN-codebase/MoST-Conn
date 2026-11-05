import os
import shutil
import re
from multiprocessing import Pool, cpu_count

# 配置路径
csv_file = "/home/csy/TranscriptomicConnectome/data/dendritic morphology/filtered_101k.csv"
source_dir = "/home/csy/TranscriptomicConnectome/data/dendritic morphology/SEU-ALLEN_auto_dendrites_v2_179k"
dest_dir = "/home/csy/TranscriptomicConnectome/data/dendritic morphology/SEU-ALLEN_auto_dendrities_v2_filtered_101k"

# 创建目标目录（如不存在）
os.makedirs(dest_dir, exist_ok=True)

# 1. 读取 CSV 中的所有名称
names_to_find = set()
with open(csv_file, "r") as f:
    for line in f:
        name = line.strip()
        if name:
            names_to_find.add(name)

print(f"CSV 中共有 {len(names_to_find)} 个唯一名称待查找")

# 2. 获取源目录中所有文件名
source_files = os.listdir(source_dir)
print(f"源目录中共有 {len(source_files)} 个文件")

# 3. 用正则提取核心标识 + set 精确匹配（O(N) 复杂度）
# 文件名格式: SEU-ALLEN_local_{prefix}_{csv_name}_CCFv3.swc
# CSV名称格式: XXXX_XXXX_XXXX
pattern = re.compile(r'^SEU-ALLEN_local_\d+_(\d+_\d+_\d+)_CCFv3\.swc$')

file_to_copy = {}  # {csv_name: full_filename}

for fname in source_files:
    match = pattern.match(fname)
    if match:
        csv_name = match.group(1)
        if csv_name in names_to_find:
            file_to_copy[csv_name] = fname

print(f"正则匹配完成，找到 {len(file_to_copy)} 个待复制文件")

# 4. 多进程并行复制文件
def copy_file(args):
    """单文件复制函数（供多进程调用）"""
    csv_name, full_filename = args
    src_path = os.path.join(source_dir, full_filename)
    dst_path = os.path.join(dest_dir, full_filename)
    try:
        shutil.copy2(src_path, dst_path)
        return (csv_name, True, None)
    except Exception as e:
        return (csv_name, False, str(e))

# 准备任务列表
tasks = list(file_to_copy.items())

# 使用多进程复制（复制是IO密集型，多进程可显著加速）
num_workers = min(cpu_count(), 8)
print(f"使用 {num_workers} 个进程并行复制 {len(tasks)} 个文件...")

with Pool(num_workers) as pool:
    results = pool.map(copy_file, tasks)

# 5. 统计结果
found = sum(1 for r in results if r[1])
copy_errors = [r for r in results if not r[1]]
not_found = [name for name in names_to_find if name not in file_to_copy]

# 输出统计信息
print(f"\n===== 复制完成 =====")
print(f"成功复制: {found} 个文件")

if copy_errors:
    print(f"复制失败: {len(copy_errors)} 个文件")
    for err in copy_errors[:5]:
        print(f"  - {err[0]}: {err[2]}")
    if len(copy_errors) > 5:
        print(f"  ... 还有 {len(copy_errors) - 5} 个失败")

print(f"未找到: {len(not_found)} 个名称")

if not_found:
    print(f"\n未找到的前 20 个名称示例:")
    for name in not_found[:20]:
        print(f"  - {name}")
    if len(not_found) > 20:
        print(f"  ... 还有 {len(not_found) - 20} 个未显示")

# 最终验证
dest_files = os.listdir(dest_dir)
print(f"\n目标目录现有文件数: {len(dest_files)}")