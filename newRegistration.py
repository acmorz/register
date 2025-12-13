#合并网格加速配准
import torch
import copy
import numpy as np
from SC2_PCR import Matcher
from collections import defaultdict
import time
import open3d as o3d
import random
import os
from scipy import spatial
from sklearn.neighbors import KDTree
import glob

# 设置随机种子
random.seed(42)


# ==================== 从 newRegistration 移植的函数 ====================

def calculate_component_dispersion(component_mesh):
    """
    计算连通分量的离散度
    """
    try:
        vertices = np.asarray(component_mesh.vertices)

        if len(vertices) == 0:
            return 0.0

        centroid = np.mean(vertices, axis=0)
        distances = np.linalg.norm(vertices - centroid, axis=1)
        dispersion = np.std(distances)

        return dispersion
    except Exception as e:
        print(f"计算离散度时出错: {e}")
        return 0.0


def keep_largest_connected_component(mesh):
    """
    保留网格中最大的连通组件
    """
    try:
        triangle_clusters, cluster_n_triangles, cluster_area = (
            mesh.cluster_connected_triangles())

        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        largest_cluster_idx = cluster_n_triangles.argmax()
        triangles_to_remove = triangle_clusters != largest_cluster_idx

        largest_mesh = mesh.remove_triangles_by_mask(triangles_to_remove)

        if largest_mesh is None:
            print("警告: remove_triangles_by_mask 返回 None，使用原始网格")
            return mesh

        largest_mesh = largest_mesh.remove_unreferenced_vertices()

        print(f"最大连通组件: {cluster_n_triangles[largest_cluster_idx]} 个三角形")
        print(f"总共 {len(cluster_n_triangles)} 个连通组件")

        return largest_mesh
    except Exception as e:
        print(f"处理连通组件时出错: {e}")
        return mesh


def extract_connected_components(mesh, min_triangles=8000):
    """
    提取网格中的连通组件但不保存文件，返回组件信息列表
    """
    try:
        triangle_clusters, cluster_n_triangles, cluster_area = (
            mesh.cluster_connected_triangles())

        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        print(f"\n发现 {len(cluster_n_triangles)} 个连通组件")

        all_components_info = []

        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)

        for i in range(len(cluster_n_triangles)):
            component_triangle_indices = np.where(triangle_clusters == i)[0]
            component_triangles = triangles[component_triangle_indices]

            used_vertices_indices = np.unique(component_triangles.flatten())
            used_vertices = vertices[used_vertices_indices]

            vertex_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(used_vertices_indices)}

            remapped_triangles = []
            for triangle in component_triangles:
                new_triangle = [vertex_mapping[triangle[0]],
                                vertex_mapping[triangle[1]],
                                vertex_mapping[triangle[2]]]
                remapped_triangles.append(new_triangle)

            remapped_triangles = np.array(remapped_triangles)

            component_mesh = o3d.geometry.TriangleMesh()
            component_mesh.vertices = o3d.utility.Vector3dVector(used_vertices)
            component_mesh.triangles = o3d.utility.Vector3iVector(remapped_triangles)
            component_mesh.compute_vertex_normals()

            dispersion = calculate_component_dispersion(component_mesh)

            component_info = {
                'index': i,
                'mesh': component_mesh,
                'triangle_count': len(component_mesh.triangles),
                'dispersion': dispersion
            }
            all_components_info.append(component_info)

            status = "保留" if component_info['triangle_count'] >= min_triangles else "跳过"
            print(f"组件 {i}: {component_info['triangle_count']} 个三角形, 离散度: {dispersion:.4f} [{status}]")

        # 只返回满足三角形数量要求的组件
        valid_components = [info for info in all_components_info if info['triangle_count'] >= min_triangles]

        print(f"\n成功保留 {len(valid_components)} 个连通组件 (共 {len(all_components_info)} 个组件)")

        # 打印统计信息
        if all_components_info:
            dispersions = [info['dispersion'] for info in all_components_info]
            triangle_counts = [info['triangle_count'] for info in all_components_info]

            print(f"\n所有连通分量离散度统计:")
            print(f"  最小离散度: {min(dispersions):.4f}")
            print(f"  最大离散度: {max(dispersions):.4f}")
            print(f"  平均离散度: {np.mean(dispersions):.4f}")
            print(f"  离散度标准差: {np.std(dispersions):.4f}")

            print(f"\n所有连通分量三角形数量统计:")
            print(f"  最小三角形数: {min(triangle_counts)}")
            print(f"  最大三角形数: {max(triangle_counts)}")
            print(f"  平均三角形数: {np.mean(triangle_counts):.1f}")
            print(f"  三角形数标准差: {np.std(triangle_counts):.1f}")

        return valid_components

    except Exception as e:
        print(f"提取连通组件时出错: {e}")
        import traceback
        traceback.print_exc()
        return []


def merge_components(components):
    """
    合并多个连通分量网格为一个整体网格
    """
    if not components:
        return None

    # 初始化合并后的网格
    merged_mesh = o3d.geometry.TriangleMesh()
    all_vertices = []
    all_triangles = []
    vertex_offset = 0

    # 遍历所有组件，合并顶点和三角形
    for i, component_info in enumerate(components):
        component_mesh = component_info['mesh']
        vertices = np.asarray(component_mesh.vertices)
        triangles = np.asarray(component_mesh.triangles)

        # 添加顶点
        all_vertices.extend(vertices)

        # 添加三角形，并更新顶点索引
        remapped_triangles = triangles + vertex_offset
        all_triangles.extend(remapped_triangles)

        # 更新顶点偏移量
        vertex_offset += len(vertices)

        print(f"  合并组件 {i}: {len(vertices)} 个顶点, {len(triangles)} 个三角形")

    # 创建合并后的网格
    merged_mesh.vertices = o3d.utility.Vector3dVector(np.array(all_vertices))
    merged_mesh.triangles = o3d.utility.Vector3iVector(np.array(all_triangles))
    merged_mesh.compute_vertex_normals()

    print(f"\n合并完成: 总共 {len(all_vertices)} 个顶点, {len(all_triangles)} 个三角形")
    return merged_mesh


def preprocess_and_find_extra_mesh(a_path, b_path, output_path, distance_threshold=0.5):
    """
    预处理两个模型，找出A比B多的网格部分，返回连通组件信息但不保存文件
    """
    try:
        print("正在读取模型A...")
        mesh_a = o3d.io.read_triangle_mesh(a_path)
        print("正在读取模型B...")
        mesh_b = o3d.io.read_triangle_mesh(b_path)

        if len(mesh_a.vertices) == 0 or len(mesh_b.vertices) == 0:
            print("错误：读取的网格为空！")
            return []

        print(f"预处理前 - 模型A: {len(mesh_a.vertices)} 个顶点, {len(mesh_a.triangles)} 个三角形")
        print(f"预处理前 - 模型B: {len(mesh_b.vertices)} 个顶点, {len(mesh_b.triangles)} 个三角形")

        print("\n正在处理模型A的连通组件...")
        mesh_a_largest = mesh_a

        print("\n正在处理模型B的连通组件...")
        mesh_b_largest = mesh_b

        print(f"\n预处理后 - 模型A: {len(mesh_a_largest.vertices)} 个顶点, {len(mesh_a_largest.triangles)} 个三角形")
        print(f"预处理后 - 模型B: {len(mesh_b_largest.vertices)} 个顶点, {len(mesh_b_largest.triangles)} 个三角形")

        vertices_a = np.asarray(mesh_a_largest.vertices)
        triangles_a = np.asarray(mesh_a_largest.triangles)
        vertices_b = np.asarray(mesh_b_largest.vertices)

        print("\n正在构建KDTree...")
        tree_b = KDTree(vertices_b)

        print("正在查找差异顶点...")
        distances, indices = tree_b.query(vertices_a, k=1)
        different_vertices_mask = distances.flatten() > distance_threshold

        print("正在查找差异三角形...")
        different_triangles_indices = []

        for i, triangle in enumerate(triangles_a):
            if (different_vertices_mask[triangle[0]] or
                    different_vertices_mask[triangle[1]] or
                    different_vertices_mask[triangle[2]]):
                different_triangles_indices.append(i)

        different_triangles = triangles_a[different_triangles_indices]

        print(f"找到 {len(different_triangles)} 个不同的三角形")

        if len(different_triangles) == 0:
            print("没有找到差异部分！")
            return []

        used_vertices_indices = np.unique(different_triangles.flatten())
        used_vertices = vertices_a[used_vertices_indices]

        vertex_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(used_vertices_indices)}

        remapped_triangles = []
        for triangle in different_triangles:
            new_triangle = [vertex_mapping[triangle[0]],
                            vertex_mapping[triangle[1]],
                            vertex_mapping[triangle[2]]]
            remapped_triangles.append(new_triangle)

        remapped_triangles = np.array(remapped_triangles)

        print("正在创建输出网格...")
        result_mesh = o3d.geometry.TriangleMesh()
        result_mesh.vertices = o3d.utility.Vector3dVector(used_vertices)
        result_mesh.triangles = o3d.utility.Vector3iVector(remapped_triangles)
        result_mesh.compute_vertex_normals()

        # 保存整体结果网格（可选）
        print(f"正在保存整体结果到 {output_path}...")
        o3d.io.write_triangle_mesh(output_path, result_mesh)
        print(f"最终结果: {len(used_vertices)} 个顶点, {len(remapped_triangles)} 个三角形")

        # 提取连通组件但不保存文件
        print("\n=== 提取连通组件 ===")
        components = extract_connected_components(result_mesh)

        print("预处理完成！")
        return components

    except Exception as e:
        print(f"处理过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return []


def find_marker_folders(directory):
    """
    在指定目录下查找所有以_marker结尾的文件夹
    """
    marker_folders = []

    for item in os.listdir(directory):
        item_path = os.path.join(directory, item)
        if os.path.isdir(item_path) and item.endswith('_marker'):
            marker_folders.append(item_path)

    return marker_folders


def find_file_pairs_in_folder(folder_path):
    """
    在指定的文件夹中查找对应的文件对
    """
    file_pairs = []

    folder_name = os.path.basename(folder_path)
    case_number = folder_name.replace('_marker', '')

    possible_pairs_with_prefix = [
        (f"{case_number}_LowerJawmarker.ply", f"{case_number}_LowerJaw.ply"),
        (f"{case_number}_UpperJawmarker.ply", f"{case_number}_UpperJaw.ply")
    ]

    possible_pairs_without_prefix = [
        ("LowerJawmarker.ply", "LowerJaw.ply"),
        ("UpperJawmarker.ply", "UpperJaw.ply")
    ]

    for marker_file, base_file in possible_pairs_with_prefix:
        marker_path = os.path.join(folder_path, marker_file)
        base_path = os.path.join(folder_path, base_file)

        if os.path.exists(marker_path) and os.path.exists(base_path):
            file_pairs.append((marker_path, base_path, case_number, "Lower" if "Lower" in marker_file else "Upper"))
            print(f"找到带前缀文件对: {marker_file} 和 {base_file}")

    if not file_pairs:
        for marker_file, base_file in possible_pairs_without_prefix:
            marker_path = os.path.join(folder_path, marker_file)
            base_path = os.path.join(folder_path, base_file)

            if os.path.exists(marker_path) and os.path.exists(base_path):
                file_pairs.append((marker_path, base_path, case_number, "Lower" if "Lower" in marker_file else "Upper"))
                print(f"找到不带前缀文件对: {marker_file} 和 {base_file}")

    return file_pairs


# ==================== 配准相关函数 ====================

def estimate_normal(pcd, radius=0.06, max_nn=30):
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))


def extract_fpfh_features(raw_src_pcd, raw_tgt_pcd, downsample, isdownsample=False):
    estimate_normal(raw_src_pcd, radius=downsample * 2)
    if isdownsample:
        src_pcd = raw_src_pcd.voxel_down_sample(downsample)
    else:
        src_pcd = raw_src_pcd
    src_keypts = np.array(src_pcd.points)
    src_features = o3d.pipelines.registration.compute_fpfh_feature(src_pcd, o3d.geometry.KDTreeSearchParamHybrid(
        radius=downsample * 5, max_nn=100))
    src_features = np.array(src_features.data).T
    src_features = src_features / (np.linalg.norm(src_features, axis=1, keepdims=True) + 1e-6)

    estimate_normal(raw_tgt_pcd, radius=downsample * 2)
    tgt_pcd = raw_tgt_pcd.voxel_down_sample(downsample)
    tgt_keypts = np.array(tgt_pcd.points)
    tgt_features = o3d.pipelines.registration.compute_fpfh_feature(tgt_pcd, o3d.geometry.KDTreeSearchParamHybrid(
        radius=downsample * 5, max_nn=100))
    tgt_features = np.array(tgt_features.data).T
    tgt_features = tgt_features / (np.linalg.norm(tgt_features, axis=1, keepdims=True) + 1e-6)

    return torch.from_numpy(src_keypts.astype(np.float32))[None], \
           torch.from_numpy(tgt_keypts.astype(np.float32))[None], \
           torch.from_numpy(src_features.astype(np.float32))[None], \
           torch.from_numpy(tgt_features.astype(np.float32))[None]


def calculate_metrics(raw_src_pcd, raw_tgt_pcd, r, ter_file_name="test"):
    src_points = np.asarray(raw_src_pcd.points)
    tgt_points = np.asarray(raw_tgt_pcd.points)
    tgt_kdtree = spatial.KDTree(tgt_points)
    distances, _ = tgt_kdtree.query(src_points, k=1)

    coverage = (distances <= r).mean() * 100
    mse = np.mean(distances ** 2)
    mae = np.mean(np.abs(distances))
    median_error = np.median(distances)
    max_distance = np.max(distances)
    min_distance = np.min(distances)

    metrics = {
        'search_radius': r,
        'coverage_percentage': coverage,
        'mse': mse,
        'mae': mae,
        'median_error': median_error,
        'max_distance': max_distance,
        'min_distance': min_distance
    }

    report = f"""文件：{ter_file_name}
[参数设置]
搜索半径: {r:.4f}
覆盖点比例: {coverage:.2f}%
最大距离: {max_distance:.4f}
最小距离: {min_distance:.4f}
均方误差(MSE): {mse:.4f}
平均绝对误差(MAE): {mae:.4f}
中位数误差: {median_error:.4f}
=== 报告结束 ===\n
"""

    print(report)
    return metrics


def register_merged_mesh_cpu(merged_mesh, src_mesh_path, output_dir,components_count):
    """
    对合并后的网格进行配准处理
    """
    print(f"\n开始处理合并后的网格 (包含 {components_count} 个连通分量)")

    start_time = time.perf_counter()

    try:
        # 读取标准扫描头
        src_mesh = o3d.io.read_triangle_mesh(src_mesh_path)
        src_mesh.compute_vertex_normals()

        # 设置CUDA环境变量
        os.environ['CUDA_VISIBLE_DEVICES'] = "0"
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

        # 转换为点云 - 根据合并后的网格大小调整采样点数量
        # if len(merged_mesh.vertices) > 10000:
        #     target_points = min(40000, len(merged_mesh.vertices) * 3)
        # else:
        target_points = 25000

        src_points = 10000

        raw_tgt_pcd = merged_mesh.sample_points_poisson_disk(number_of_points=target_points)
        raw_src_pcd = src_mesh.sample_points_poisson_disk(number_of_points=src_points)

        print(f"目标点云采样点数量：{len(raw_tgt_pcd.points)}")
        print(f"源点云采样点数量：{len(raw_src_pcd.points)}")

        # 配准参数设置
        downsample = 0.1
        matcher = Matcher(
            inlier_threshold=0.1,
            num_node='all',
            use_mutual=True,
            d_thre=0.1,
            num_iterations=800,
            ratio=0.2,
            nms_radius=0.1,
            max_points=target_points,
            k1=45,
            k2=30
        )

        # 特征提取和配准
        src_pts, tgt_pts, src_features, tgt_features = extract_fpfh_features(
            raw_src_pcd, raw_tgt_pcd, downsample)

        pred_trans, _, _, _ = matcher.estimator(
            src_pts, tgt_pts, src_features, tgt_features)

        sc2_transformation = pred_trans.cpu().numpy().astype(np.float64).reshape(4, 4)
        raw_src_pcd.transform(sc2_transformation)
        src_mesh.transform(sc2_transformation)

        # ICP精配准
        icp_result = o3d.pipelines.registration.registration_icp(
            raw_src_pcd, raw_tgt_pcd, 0.05,
            np.identity(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=3000)
        )

        # 应用最终变换
        final_transformation = icp_result.transformation
        match_time = time.perf_counter() - start_time

        raw_src_pcd.transform(final_transformation)
        src_mesh.transform(final_transformation)

        # 计算配准指标
        metrics = calculate_metrics(raw_src_pcd, raw_tgt_pcd, 0.1, f"Jaw_merged")

        final_transformation = sc2_transformation @ icp_result.transformation

        # 检查配准质量
        coverage = metrics['coverage_percentage']
        mse = metrics['mse']

        if coverage < 50 or mse > 0.02:
            print(f"合并网格配准质量不满足要求: 覆盖点比例={coverage:.2f}% (<50%), MSE={mse:.4f} (>0.015)")
            print("跳过保存该合并网格")
            return {
                "status": "skipped",
                "reason": f"配准质量不满足要求 (覆盖点比例: {coverage:.2f}%, MSE: {mse:.4f})",
                "coverage": coverage,
                "mse": mse,
                "time_used": match_time
            }

        print(f"合并网格配准成功! 用时: {match_time:.2f}秒")

        # 保存结果
        os.makedirs(output_dir, exist_ok=True)

        # 保存变换矩阵
        transformation_path = os.path.join(output_dir, "transformation_matrix.txt")
        np.savetxt(transformation_path, final_transformation)

        # 保存配准后的网格
        registered_mesh_path = os.path.join(output_dir, "registered_mesh.ply")
        o3d.io.write_triangle_mesh(registered_mesh_path, src_mesh)

        # 保存配准后的点云
        registered_pcd_path = os.path.join(output_dir, "registered_pointcloud.ply")
        o3d.io.write_point_cloud(registered_pcd_path, raw_src_pcd)

        # 对原始合并网格应用逆变换
        inverse_transformation = np.linalg.inv(final_transformation)
        transformed_merged = copy.deepcopy(merged_mesh)
        transformed_merged.transform(inverse_transformation)

        # 保存变换后的合并网格
        transformed_merged_path = os.path.join(output_dir, "transformed_merged_mesh.ply")
        o3d.io.write_triangle_mesh(transformed_merged_path, transformed_merged)
        print(f"变换后的合并网格已保存到: {transformed_merged_path}")

        # 保存原始合并网格
        original_merged_path = os.path.join(output_dir, "original_merged_mesh.ply")
        o3d.io.write_triangle_mesh(original_merged_path, merged_mesh)

        return {
            "status": "success",
            "time_used": match_time,
            "output_dir": output_dir,
            "transformation_matrix": final_transformation,
            "coverage": coverage,
            "mse": mse,
            "original_merged_mesh": original_merged_path,
            "transformed_merged_mesh": transformed_merged_path,
            "components_count": components_count
        }

    except Exception as e:
        return {
            "status": "failed",
            "error": str(e),
            "time_used": time.perf_counter() - start_time
        }


def register_merged_mesh_gpu(merged_mesh, src_mesh_path, output_dir, components_count):
    print(f"\n开始处理合并后的网格 (包含 {components_count} 个连通分量)")
    start_time = time.perf_counter()
    try:
        src_mesh = o3d.io.read_triangle_mesh(src_mesh_path)
        src_mesh.compute_vertex_normals()
        os.environ['CUDA_VISIBLE_DEVICES'] = "0"
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
        os.environ['TORCH_USE_CUDA_DSA'] = '1'
        os.makedirs(output_dir, exist_ok=True)
        tmp_target_path = os.path.join(output_dir, "merged_target_tmp.ply")
        o3d.io.write_triangle_mesh(tmp_target_path, merged_mesh)
        raw_tgt_pcd = merged_mesh.sample_points_poisson_disk(number_of_points=5000)
        raw_src_pcd = src_mesh.sample_points_poisson_disk(number_of_points=5000)
        raw_tgt_pcd.estimate_normals()
        raw_src_pcd.estimate_normals()
        import importlib
        cpu_reg = importlib.import_module("ScannerPython.registration")
        # 与 test.py 保持一致的调用顺序：先传扫描头，再传合并网格
        T_total = cpu_reg.register(src_mesh_path, tmp_target_path)
        raw_src_pcd.transform(T_total)
        src_mesh.transform(T_total)
        metrics = calculate_metrics(raw_src_pcd, raw_tgt_pcd, 0.1, "Jaw_merged")
        coverage = metrics['coverage_percentage']
        mse = metrics['mse']
        match_time = time.perf_counter() - start_time
        # 不做阈值跳过，保持与 registration.register 的行为一致，直接输出结果
        transformation_path = os.path.join(output_dir, "transformation_matrix.txt")
        np.savetxt(transformation_path, np.ascontiguousarray(T_total, dtype=np.float64))
        registered_mesh_path = os.path.join(output_dir, "registered_mesh.ply")
        o3d.io.write_triangle_mesh(registered_mesh_path, src_mesh)
        registered_pcd_path = os.path.join(output_dir, "registered_pointcloud.ply")
        o3d.io.write_point_cloud(registered_pcd_path, raw_src_pcd)
        inverse_transformation = np.linalg.inv(T_total)
        transformed_merged = copy.deepcopy(merged_mesh)
        transformed_merged.transform(inverse_transformation)
        transformed_merged_path = os.path.join(output_dir, "transformed_merged_mesh.ply")
        o3d.io.write_triangle_mesh(transformed_merged_path, transformed_merged)
        original_merged_path = os.path.join(output_dir, "original_merged_mesh.ply")
        o3d.io.write_triangle_mesh(original_merged_path, merged_mesh)
        return {
            "status": "success",
            "time_used": match_time,
            "output_dir": output_dir,
            "transformation_matrix": np.ascontiguousarray(T_total, dtype=np.float64),
            "coverage": coverage,
            "mse": mse,
            "original_merged_mesh": original_merged_path,
            "transformed_merged_mesh": transformed_merged_path,
            "components_count": components_count
        }
    except Exception as e:
        return {
            "status": "failed",
            "error": str(e),
            "time_used": time.perf_counter() - start_time
        }


# def batch_process_with_registration0(directory="./test/", src_mesh_path=None):
#     """
#     批量处理目录下的所有marker文件夹
#     """
#     print(f"开始批量处理目录: {directory}")

#     # 记录总时间
#     total_start_time = time.perf_counter()

#     # 用于存储每个文件的时间信息
#     file_times = []

#     marker_folders = find_marker_folders(directory)

#     if not marker_folders:
#         print("未找到任何marker文件夹！")
#         return file_times

#     print(f"找到 {len(marker_folders)} 个marker文件夹:")
#     for folder in marker_folders:
#         print(f"  - {folder}")

#     for folder in marker_folders:
#         print(f"\n{'=' * 50}")
#         print(f"处理文件夹: {folder}")
#         print(f"{'=' * 50}")

#         file_pairs = find_file_pairs_in_folder(folder)

#         if not file_pairs:
#             print(f"在 {folder} 中未找到匹配的文件对")
#             continue

#         for marker_file, base_file, case_number, jaw_type in file_pairs:
#             print(f"\n--- 处理案例 {case_number} ({jaw_type}Jaw) ---")
#             print(f"Marker文件: {marker_file}")
#             print(f"基础文件: {base_file}")

#             # 记录单个文件的开始时间
#             file_start_time = time.perf_counter()

#             # 生成输出文件名
#             output_file = os.path.join(folder, f"{case_number}_{jaw_type}Jaw_result.ply")

#             # 第一步：进行预处理和差异提取，获取连通分量（不保存文件）
#             print("\n=== 第一步：预处理和差异提取 ===")
#             components = preprocess_and_find_extra_mesh(marker_file, base_file, output_file)

#             if not components:
#                 print("未找到有效的连通分量，跳过配准步骤")
#                 file_end_time = time.perf_counter()
#                 file_time = file_end_time - file_start_time
#                 file_times.append({
#                     'case': case_number,
#                     'jaw_type': jaw_type,
#                     'file_path': marker_file,
#                     'time_seconds': file_time,
#                     'status': 'no_components'
#                 })
#                 print(f"案例 {case_number} ({jaw_type}Jaw) 处理完成，用时: {file_time:.2f}秒")
#                 continue

#             # 第二步：合并所有保留的连通分量
#             print(f"\n=== 第二步：合并 {len(components)} 个保留的连通分量 ===")
#             merged_mesh = merge_components(components)

#             if merged_mesh is None or len(merged_mesh.vertices) == 0:
#                 print("合并后的网格为空，跳过配准步骤")
#                 file_end_time = time.perf_counter()
#                 file_time = file_end_time - file_start_time
#                 file_times.append({
#                     'case': case_number,
#                     'jaw_type': jaw_type,
#                     'file_path': marker_file,
#                     'time_seconds': file_time,
#                     'status': 'merged_empty'
#                 })
#                 print(f"案例 {case_number} ({jaw_type}Jaw) 处理完成，用时: {file_time:.2f}秒")
#                 continue

#             # 第三步：对合并后的网格进行配准
#             print(f"\n=== 第三步：对合并后的网格进行配准 ===")

#             # 创建配准结果目录
#             registration_output_dir = os.path.join(folder, f"{case_number}_{jaw_type}Jaw_registration_results")
#             os.makedirs(registration_output_dir, exist_ok=True)

#             # 对合并后的网格进行配准
#             result = register_merged_mesh_cpu(
#                 merged_mesh, src_mesh_path, registration_output_dir,
#                 len(components)
#             )

#             # 记录单个文件的结束时间
#             file_end_time = time.perf_counter()
#             file_time = file_end_time - file_start_time

#             # 保存时间信息
#             file_times.append({
#                 'case': case_number,
#                 'jaw_type': jaw_type,
#                 'file_path': marker_file,
#                 'time_seconds': file_time,
#                 'total_components': len(components),
#                 'status': result['status'],
#                 'registration_time': result.get('time_used', 0),
#                 'coverage': result.get('coverage', 0),
#                 'mse': result.get('mse', 0)
#             })

#             # 保存配准结果汇总
#             summary_file = os.path.join(registration_output_dir, "registration_summary.txt")
#             with open(summary_file, 'w') as f:
#                 f.write(f"案例: {case_number} ({jaw_type}Jaw)\n")
#                 f.write(f"合并前的连通分量数: {len(components)}\n")
#                 f.write(f"合并后的网格顶点数: {len(merged_mesh.vertices)}\n")
#                 f.write(f"合并后的网格三角形数: {len(merged_mesh.triangles)}\n")
#                 f.write(f"配准状态: {result['status']}\n")
#                 f.write(f"总处理时间: {file_time:.2f}秒\n")
#                 f.write(f"配准算法用时: {result.get('time_used', 0):.2f}秒\n")

#                 if result['status'] == 'success':
#                     f.write(f"覆盖点比例: {result.get('coverage', 0):.2f}%\n")
#                     f.write(f"MSE: {result.get('mse', 0):.4f}\n")
#                     f.write(f"原始合并网格: {result.get('original_merged_mesh', 'N/A')}\n")
#                     f.write(f"变换后合并网格: {result.get('transformed_merged_mesh', 'N/A')}\n")
#                 elif result['status'] == 'skipped':
#                     f.write(f"跳过原因: {result.get('reason', 'N/A')}\n")
#                 elif result['status'] == 'failed':
#                     f.write(f"错误信息: {result.get('error', 'N/A')}\n")

#                 f.write("\n原始连通分量信息:\n")
#                 for i, component_info in enumerate(components):
#                     f.write(f"  组件 {i}: {component_info['triangle_count']} 个三角形, "
#                             f"离散度: {component_info['dispersion']:.4f}\n")

#             print(f"配准结果汇总已保存到: {summary_file}")
#             print(f"完成处理: {case_number}_{jaw_type}Jaw")

#     # 计算总时间和平均时间
#     total_end_time = time.perf_counter()
#     total_time = total_end_time - total_start_time

#     if file_times:
#         avg_time = total_time / len(file_times)

#         # 统计成功、跳过、失败的数量
#         successful_files = [ft for ft in file_times if ft['status'] == 'success']
#         skipped_files = [ft for ft in file_times if ft['status'] == 'skipped']
#         failed_files = [ft for ft in file_times if ft['status'] == 'failed']
#         no_components_files = [ft for ft in file_times if ft['status'] == 'no_components']
#         merged_empty_files = [ft for ft in file_times if ft['status'] == 'merged_empty']

#         print(f"\n{'=' * 60}")
#         print(f"时间统计报告:")
#         print(f"{'=' * 60}")
#         print(f"总处理文件数: {len(file_times)}")
#         print(f"总处理时间: {total_time:.2f}秒 ({total_time / 60:.2f}分钟)")
#         print(f"平均每个文件处理时间: {avg_time:.2f}秒")
#         print(f"\n处理结果统计:")
#         print(f"  成功配准: {len(successful_files)} 个文件")
#         print(f"  跳过配准(质量不满足): {len(skipped_files)} 个文件")
#         print(f"  配准失败: {len(failed_files)} 个文件")
#         print(f"  无连通分量: {len(no_components_files)} 个文件")
#         print(f"  合并后网格为空: {len(merged_empty_files)} 个文件")

#         # 打印每个文件的详细时间
#         print(f"\n各文件处理时间详情:")
#         for i, file_time_info in enumerate(file_times, 1):
#             print(f"  {i}. {file_time_info['case']}_{file_time_info['jaw_type']}Jaw: "
#                   f"{file_time_info['time_seconds']:.2f}秒 "
#                   f"(状态: {file_time_info['status']})")

#             if file_time_info['status'] == 'success':
#                 print(f"     连通分量: {file_time_info['total_components']}个, "
#                       f"配准时间: {file_time_info['registration_time']:.2f}秒, "
#                       f"覆盖点比例: {file_time_info['coverage']:.2f}%, "
#                       f"MSE: {file_time_info['mse']:.4f}")
#             elif file_time_info['status'] == 'skipped':
#                 print(f"     连通分量: {file_time_info['total_components']}个, "
#                       f"配准时间: {file_time_info['registration_time']:.2f}秒, "
#                       f"覆盖点比例: {file_time_info['coverage']:.2f}%, "
#                       f"MSE: {file_time_info['mse']:.4f}")

#     return file_times

def batch_process_with_registration(marker_file, base_file, src_mesh_path):
    print(f"带扫描杆的模型文件: {marker_file}")
    print(f"不带扫描杆的模型文件: {base_file}")

    folder_path = os.path.dirname(marker_file)
    output_file = os.path.join(folder_path, f"components.ply")

    components = preprocess_and_find_extra_mesh(marker_file, base_file, output_file)
    if not components:
        print("无有效连通分量")
        return np.identity(4, dtype=np.float64)

    registration_output_dir = os.path.join(folder_path, f"registration_results")
    os.makedirs(registration_output_dir, exist_ok=True)
    
    merged_mesh = merge_components(components)
    if merged_mesh is None or len(merged_mesh.vertices) == 0:
        print("合并后的网格为空")
        return np.identity(4, dtype=np.float64)

    result = register_merged_mesh_cpu(
        merged_mesh,
        src_mesh_path,
        registration_output_dir,
        len(components)
    )

    if result.get("status") != "success":
        return np.identity(4, dtype=np.float64)

    return np.ascontiguousarray(result["transformation_matrix"], dtype=np.float64)




import sys
from datetime import datetime


class Logger:
    def __init__(self, log_file):
        self.console = sys.stdout
        self.log = open(log_file, 'w', encoding='utf-8')

    def write(self, message):
        self.console.write(message)
        self.log.write(message)

    def flush(self):
        self.console.flush()
        self.log.flush()

    def close(self):
        self.log.close()


# if __name__ == "__main__":
#     standard_mesh_path = "./data/head/Scan D45 6mm.stl"
#     test_directory = "./data/"

#     log_dir = "./logs"
#     os.makedirs(log_dir, exist_ok=True)
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     log_file = os.path.join(log_dir, f"registration_log_{timestamp}.txt")

#     sys.stdout = Logger(log_file)

    # try:
    #     file_times = batch_process_with_registration(test_directory, src_mesh_path=standard_mesh_path)
    #     print("\n批量处理完成！")

    #     # 在日志中也保存时间统计
    #     if file_times:
    #         total_time = sum(ft['time_seconds'] for ft in file_times)
    #         avg_time = total_time / len(file_times)
    #         print(f"\n时间统计已保存到日志:")
    #         print(f"总处理文件数: {len(file_times)}")
    #         print(f"总处理时间: {total_time:.2f}秒")
    #         print(f"平均每个文件处理时间: {avg_time:.2f}秒")

    # finally:
    #     sys.stdout.close()
    #     sys.stdout = sys.__stdout__
    #     print(f"日志已保存到：{log_file}")
    # scannerHead_path=r"F:\demo1.9.1\dev\database\Adin_R\scannerHead\D45 Scan8mm.stl"
    # marker_file=r"F:\Data\7_16\001318_marker\UpperJaw_marker.obj"
    # base_file=r"F:\Data\7_16\001318_marker\UpperJaw_upper.obj"
    # result=batch_process_with_registration(marker_file, base_file, scannerHead_path)
    # print(result)
