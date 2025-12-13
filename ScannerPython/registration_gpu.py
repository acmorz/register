'''
(1) 功能说明：扫描杆匹配预处理，PCA求主轴方向，RANSAC拟合平面（GPU加速版）
(2) 开发单位：电子科技大学数字媒体技术团队
(3) 作者：蔡洪斌 樊世豪
(4) 联系方式：QQ7849952 QQ1360532588
(5) 创建日期：2025-01-02
(6) 重要修改：2025-12-04 Open3D GPU版
'''
# cython: language_level=3
import torch
import copy
import numpy as np
from SC2_PCR_gpu import Matcher
from collections import defaultdict
import time
import open3d as o3d
import random
import os
import json
import torch.cuda.amp as amp

# 固定随机种子
random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)
torch.cuda.manual_seed_all(42)
np.random.seed(42)
torch.backends.cudnn.benchmark = True  # GPU加速
torch.backends.cudnn.deterministic = True

# ===================== Open3D PointCloud GPU/CPU迁移 =====================
def pointcloud_to_cpu(pcd):
    """将Open3D PointCloud转为CPU版本（修复to()方法错误）"""
    if isinstance(pcd, o3d.cuda.pybind.geometry.PointCloud):
        # 创建新的CPU PointCloud
        cpu_pcd = o3d.geometry.PointCloud()
        cpu_pcd.points = o3d.utility.Vector3dVector(np.asarray(pcd.points))
        if pcd.has_normals():
            cpu_pcd.normals = o3d.utility.Vector3dVector(np.asarray(pcd.normals))
        if pcd.has_colors():
            cpu_pcd.colors = o3d.utility.Vector3dVector(np.asarray(pcd.colors))
        return cpu_pcd
    return pcd

def pointcloud_to_gpu(pcd):
    """将Open3D PointCloud转为GPU版本（仅当支持CUDA时）"""
    if torch.cuda.is_available() and isinstance(pcd, o3d.geometry.PointCloud):
        # 创建新的GPU PointCloud
        gpu_pcd = o3d.cuda.geometry.PointCloud()
        gpu_pcd.points = o3d.cuda.utility.Vector3dVector(np.asarray(pcd.points))
        if pcd.has_normals():
            gpu_pcd.normals = o3d.cuda.utility.Vector3dVector(np.asarray(pcd.normals))
        if pcd.has_colors():
            gpu_pcd.colors = o3d.cuda.utility.Vector3dVector(np.asarray(pcd.colors))
        return gpu_pcd
    return pcd

# 纯PyTorch GPU版KDTree（修复K近邻索引维度）
def knn_points(points, query_points, K=2, device="cuda:0"):
    """纯PyTorch GPU版K近邻查询（确保维度匹配）"""
    points = points.to(device, dtype=torch.float32)
    query_points = query_points.to(device, dtype=torch.float32)
    
    # 计算距离矩阵 [N_query, N_points]
    dists = torch.cdist(query_points, points)
    # 取前K近邻 [N_query, K]
    knn_dists, knn_indices = torch.topk(dists, K, dim=-1, largest=False)
    
    return {"dists": knn_dists, "indices": knn_indices}

# ===================== 同步下采样点云和法线 =====================
def voxel_down_sample_with_normals(points, normals, voxel_size=0.1, device="cuda:0"):
    """纯PyTorch GPU版体素下采样（同步下采样点云和法线）"""
    points = points.to(device, dtype=torch.float32)
    normals = normals.to(device, dtype=torch.float32) if normals is not None else None
    
    # 1. 计算体素坐标（整数化）
    voxel_coords = (points / voxel_size).floor().int()  # [N, 3]
    
    # 2. 将三维体素坐标转为一维哈希值
    x = voxel_coords[:, 0]
    y = voxel_coords[:, 1]
    z = voxel_coords[:, 2]
    base1 = torch.tensor(1000000, device=device, dtype=torch.int64)
    base2 = torch.tensor(1000, device=device, dtype=torch.int64)
    hash_vals = (x.to(torch.int64) * base1 + y.to(torch.int64) * base2 + z.to(torch.int64)).flatten()
    
    # 3. 手动找每个哈希值的第一个出现位置
    sorted_indices = torch.argsort(hash_vals)
    sorted_hash = hash_vals[sorted_indices]
    
    # 找不同哈希值的边界
    diff = torch.cat([torch.tensor([1], device=device), sorted_hash[1:] - sorted_hash[:-1]])
    unique_mask = diff != 0
    unique_indices = sorted_indices[unique_mask]
    
    # 4. 同步下采样点云和法线
    downsampled_points = points[unique_indices]
    downsampled_normals = normals[unique_indices] if normals is not None else None
    
    return downsampled_points, downsampled_normals

# ===================== FPFH特征维度匹配 =====================
def fpfh_features_simplified(points, normals, neighborhood_size=0.5, n_sample=100, device="cuda:0"):
    """纯PyTorch GPU版简化FPFH特征提取"""
    points = points.to(device, dtype=torch.float32)
    normals = normals.to(device, dtype=torch.float32) if normals is not None else torch.zeros_like(points)
    
    # 确保法线维度与点云一致
    assert points.shape[0] == normals.shape[0], f"点云数量({points.shape[0]})与法线数量({normals.shape[0]})不匹配"
    
    # K近邻查询（K不超过点云总数）
    K = min(n_sample, points.shape[0])
    if K < 2:  # 至少取2个近邻（包含自身）
        K = points.shape[0] if points.shape[0] >= 2 else 1
    
    knn = knn_points(points, points, K=K, device=device)
    knn_indices = knn["indices"]  # [N, K]
    
    # 计算相对向量 [N, K, 3]
    rel_vectors = points[knn_indices] - points.unsqueeze(1)
    # 归一化相对向量（避免除零）
    rel_norm = torch.norm(rel_vectors, dim=-1, keepdim=True) + 1e-6
    rel_vectors = rel_vectors / rel_norm
    
    # 确保法线维度正确 [N, 3] → [N, 1, 3]
    normals_expanded = normals.unsqueeze(1)  # [N, 1, 3]
    
    # 计算角度特征（确保维度匹配）
    alpha = torch.sum(normals_expanded * rel_vectors, dim=-1)  # [N, K]
    
    # 计算法线叉乘 [N, 1, 3] × [N, K, 3] = [N, K, 3]
    normals_cross = torch.cross(normals_expanded, rel_vectors, dim=-1)
    # 邻域法线 [N, K, 3]
    neighbor_normals = normals[knn_indices]
    phi = torch.sum(normals_cross * neighbor_normals, dim=-1)  # [N, K]
    
    # 计算theta角（避免除零）
    cross_cross = torch.cross(normals_expanded, rel_vectors, dim=-1)
    cross_normals = torch.cross(normals_expanded, neighbor_normals, dim=-1)
    theta_numerator = torch.sum(cross_cross * cross_normals, dim=-1)
    theta_denominator = torch.sum(normals_expanded * neighbor_normals, dim=-1) + 1e-6
    theta = torch.atan2(theta_numerator, theta_denominator)  # [N, K]
    
    # 特征平均（避免空维度）
    features = torch.cat([
        alpha.unsqueeze(-1), 
        phi.unsqueeze(-1), 
        theta.unsqueeze(-1)
    ], dim=-1)  # [N, K, 3]
    
    features = torch.mean(features, dim=1)  # [N, 3]
    features = features / (torch.norm(features, dim=-1, keepdim=True) + 1e-6)
    
    # 扩展特征维度到128维（兼容原接口）
    features = torch.cat([features] * 43, dim=-1)[:, :128]  # [N, 128]
    
    return features

def load_filtered_mesh(obj_path, json_path=None):
    """加载模型（简化版，移除JSON依赖）"""
    if not os.path.exists(obj_path):
        raise FileNotFoundError(f"模型文件不存在：{obj_path}")
    
    # 直接加载模型
    mesh = o3d.io.read_triangle_mesh(obj_path)
    if not mesh.has_vertices():
        raise ValueError(f"模型{obj_path}无顶点数据！")
    
    return mesh

def calculate_average_neighbor_distance(pcd, device):
    """GPU版点云最近邻平均距离计算"""
    pcd_cpu = pointcloud_to_cpu(pcd)
    points_np = np.asarray(pcd_cpu.points, dtype=np.float32)
    points = torch.tensor(points_np, dtype=torch.float32, device=device)
    
    # K=2（自身+1个近邻）
    knn = knn_points(points, points, K=2, device=device)
    distances = knn["dists"][:, 1]  # 排除自身
    return torch.mean(distances).cpu().numpy()

def mesh2pcd(mesh):
    """网格转点云（CPU）"""
    points = mesh.vertices
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = points
    return point_cloud

def estimate_normal(pcd, radius=0.06, max_nn=30, device="cpu"):
    """GPU版法线估计"""
    pcd_cpu = pointcloud_to_cpu(pcd)
    pcd_cpu.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))
    
    if device.type == "cuda":
        return pointcloud_to_gpu(pcd_cpu)
    return pcd_cpu

def extract_fpfh_features(raw_src_pcd, raw_tgt_pcd, downsample, isdownsample=True, device="cuda:0"):
    """GPU版FPFH特征提取"""
    # 转为CPU点云
    src_pcd_cpu = pointcloud_to_cpu(raw_src_pcd)
    tgt_pcd_cpu = pointcloud_to_cpu(raw_tgt_pcd)

    # 提取点云数据
    src_points_np = np.asarray(src_pcd_cpu.points, dtype=np.float32)
    tgt_points_np = np.asarray(tgt_pcd_cpu.points, dtype=np.float32)
    
    # 提取法线数据（确保不为空）
    src_normals_np = np.asarray(src_pcd_cpu.normals, dtype=np.float32) if src_pcd_cpu.has_normals() else np.zeros_like(src_points_np)
    tgt_normals_np = np.asarray(tgt_pcd_cpu.normals, dtype=np.float32) if tgt_pcd_cpu.has_normals() else np.zeros_like(tgt_points_np)

    # 转GPU张量
    src_points = torch.tensor(src_points_np, dtype=torch.float32, device=device)
    tgt_points = torch.tensor(tgt_points_np, dtype=torch.float32, device=device)
    
    src_normals = torch.tensor(src_normals_np, dtype=torch.float32, device=device)
    tgt_normals = torch.tensor(tgt_normals_np, dtype=torch.float32, device=device)

    # 同步下采样点云和法线
    if isdownsample:
        src_points, src_normals = voxel_down_sample_with_normals(src_points, src_normals, voxel_size=downsample, device=device)
    tgt_points, tgt_normals = voxel_down_sample_with_normals(tgt_points, tgt_normals, voxel_size=downsample, device=device)

    # 提取FPFH特征（确保维度匹配）
    src_fpfh = fpfh_features_simplified(
        src_points,
        src_normals,
        neighborhood_size=downsample * 5,
        n_sample=100,
        device=device
    )
    tgt_fpfh = fpfh_features_simplified(
        tgt_points,
        tgt_normals,
        neighborhood_size=downsample * 5,
        n_sample=100,
        device=device
    )

    # 归一化特征
    src_fpfh = src_fpfh / (torch.norm(src_fpfh, dim=1, keepdim=True) + 1e-6)
    tgt_fpfh = tgt_fpfh / (torch.norm(tgt_fpfh, dim=1, keepdim=True) + 1e-6)

    # 增加batch维度 [1, N, 3] 和 [1, N, 128]
    return src_points[None], tgt_points[None], src_fpfh[None], tgt_fpfh[None]

def calculate_metrics(raw_src_pcd, raw_tgt_pcd, r=0.1, device="cuda:0"):
    """GPU版配准指标计算"""
    src_pcd_cpu = pointcloud_to_cpu(raw_src_pcd)
    tgt_pcd_cpu = pointcloud_to_cpu(raw_tgt_pcd)

    src_points_np = np.asarray(src_pcd_cpu.points, dtype=np.float32)
    tgt_points_np = np.asarray(tgt_pcd_cpu.points, dtype=np.float32)

    src_points = torch.tensor(src_points_np, dtype=torch.float32, device=device)
    tgt_points = torch.tensor(tgt_points_np, dtype=torch.float32, device=device)

    # K=1近邻查询
    knn = knn_points(src_points, tgt_points, K=1, device=device)
    distances = knn["dists"].squeeze(1).cpu().numpy()

    # 计算指标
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

    report = f"""
[参数设置]
搜索半径: {r:.4f}
覆盖点比例: {coverage:.2f}%
最大距离: {max_distance:.4f}
最小距离: {min_distance:.4f}
均方误差(MSE): {mse:.4f}
平均绝对误差(MAE): {mae:.4f}
中位数误差: {median_error:.4f}
=== 报告结束 ===
"""
    print(report)
    return metrics

def register(ter_mesh_path, src_mesh_path):
    """GPU加速版配准主函数"""
    # 1. 初始化GPU设备
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"当前设备：{device}")
    print(f"CUDA版本：{torch.version.cuda}")
    print(f"PyTorch版本：{torch.__version__}")
    os.environ['CUDA_VISIBLE_DEVICES'] = "0"
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    os.environ['TORCH_USE_CUDA_DSA'] = '1'

    try:
        # 2. 加载模型
        start_load = time.time()
        tar_mesh = load_filtered_mesh(ter_mesh_path)
        src_mesh = load_filtered_mesh(src_mesh_path)
        # 计算法线
        tar_mesh.compute_vertex_normals()
        src_mesh.compute_vertex_normals()
        load_elapsed = time.time() - start_load
        # print(f"【步骤1：加载模型】耗时：{load_elapsed:.4f}秒")

        # 3. 模型转点云（减少采样数避免显存溢出）
        start_pcd = time.time()
        raw_tgt_pcd = tar_mesh.sample_points_poisson_disk(number_of_points=5000)  # 减少采样数
        raw_src_pcd = src_mesh.sample_points_poisson_disk(number_of_points=5000)
        # 计算点云法线
        raw_tgt_pcd.estimate_normals()
        raw_src_pcd.estimate_normals()
        pcd_elapsed = time.time() - start_pcd
        # print(f"【步骤2：转点云】耗时：{pcd_elapsed:.4f}秒")

        # 4. SC2粗配准
        start_sc2 = time.time()
        downsample = 0.1
        matcher = Matcher(
            inlier_threshold=0.1,
            num_node='all',
            use_mutual=True,
            d_thre=0.1,
            num_iterations=100,  # 减少迭代数加速
            ratio=0.2,
            nms_radius=0.1,
            max_points=5000,     # 匹配采样数
            k1=20,               # 减少K值
            k2=10,
            device=device
        )
        # 提取FPFH特征
        src_pts, tgt_pts, src_features, tgt_features = extract_fpfh_features(
            raw_src_pcd, raw_tgt_pcd, downsample, device=device)
        # SC2-PCR配准
        pred_trans, _, _, _ = matcher.estimator(src_pts, tgt_pts, src_features, tgt_features)
        sc2_transformation = pred_trans.numpy().astype(np.float64).reshape(4, 4)
        # 点云变换
        raw_src_pcd.transform(sc2_transformation)
        src_mesh.transform(sc2_transformation)
        sc2_elapsed = time.time() - start_sc2
        # print(f"【步骤3：SC2粗配准】耗时：{sc2_elapsed:.4f}秒")

        # 5. ICP精配准
        start_icp = time.time()
        src_pcd_cpu = raw_src_pcd
        tgt_pcd_cpu = raw_tgt_pcd
        
        icp_result = o3d.pipelines.registration.registration_icp(
            src_pcd_cpu, tgt_pcd_cpu, 0.05,
            np.identity(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=1000)  # 减少迭代数
        )
        final_transformation = icp_result.transformation
        raw_src_pcd.transform(final_transformation)
        src_mesh.transform(final_transformation)
        icp_elapsed = time.time() - start_icp
        # print(f"【步骤4：ICP精配准】耗时：{icp_elapsed:.4f}秒")

        # 6. 指标计算
        start_metric = time.time()
        calculate_metrics(raw_src_pcd, raw_tgt_pcd, 0.1, device=device)
        metric_elapsed = time.time() - start_metric
        # print(f"【步骤5：指标计算】耗时：{metric_elapsed:.4f}秒")

        # 7. 计算总变换矩阵
        T_total = np.dot(final_transformation, sc2_transformation)
        T_ter_to_src = np.linalg.inv(T_total)
        print("配准变换矩阵（4x4），逆矩阵：")
        print(np.round(T_ter_to_src, 4))

        # 耗时汇总
        total_core = load_elapsed + pcd_elapsed + sc2_elapsed + icp_elapsed + metric_elapsed
        # print(f"\n【核心耗时汇总】总耗时：{total_core:.4f}秒")
        return T_total
        
    except Exception as e:
        print(f"\n配准过程发生错误：{e}")
        import traceback
        traceback.print_exc()
        raise e