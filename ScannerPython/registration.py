'''
(1) 功能说明：扫描杆匹配预处理，PCA求主轴方向，RANSAC拟合平面
(2) 开发单位：电子科技大学数字媒体技术团队
(3) 作者：蔡洪斌 樊世豪
(4) 联系方式：QQ7849952 QQ1360532588
(5) 创建日期：2025-01-02
(6) 重要修改：2025-01-20 增加ICP算法进行精配准 保存SC2和ICP两个拼接结果 可进行对比
            2025-03-18 多尺度ICP精配准 解决SC2拼接后旋转不准确的问题
'''
# cython: language_level=3
import torch
import copy
import numpy as np
from SC2_PCR import Matcher
from collections import defaultdict
import time
import open3d as o3d
import random
import os
import json
from scipy import spatial
# 设定一个固定的随机种子
# 设置随机种子
random.seed(42)  # 设置Python标准库的随机种子
#o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Debug)

from scipy.spatial import KDTree

def load_filtered_mesh(obj_path, json_path):
    if not os.path.exists(obj_path):
        raise FileNotFoundError(f"OBJ文件不存在：{obj_path}")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON文件不存在：{json_path}")
    """ 加载并过滤带标签的OBJ模型，返回Open3D三角网格对象 """
    # 读取标签文件
    with open(json_path, "r") as f:
        labels = json.load(f)["labels"]

    # 筛选有效顶点索引 (0-based)
    valid_indices = {i for i, label in enumerate(labels) if 900 <= label <= 1000}

    # 解析原始OBJ顶点和面
    original_vertices = []
    original_faces = []

    with open(obj_path, "r") as f:
        for line in f:
            if line.startswith("v "):
                original_vertices.append(line.strip())
            elif line.startswith("f "):
                original_faces.append(line.strip())

    # 生成顶点映射和新顶点列表
    index_map = {}  # 旧索引(1-based) -> 新索引(1-based)
    filtered_vertices = []
    new_v_idx = 0

    for old_v_idx in range(len(original_vertices)):
        if old_v_idx in valid_indices:
            index_map[old_v_idx + 1] = new_v_idx + 1  # OBJ使用1-based索引
            filtered_vertices.append(original_vertices[old_v_idx])
            new_v_idx += 1

    # 转换顶点为numpy数组
    vertex_array = np.zeros((len(filtered_vertices), 3), dtype=np.float32)
    for i, v_str in enumerate(filtered_vertices):
        vertex_array[i] = [float(x) for x in v_str.split()[1:4]]

    # 筛选有效面并转换索引
    triangle_array = []
    for face in original_faces:
        parts = face.split()[1:]  # 分割顶点定义
        valid_face = True
        face_indices = []

        for part in parts:
            v_idx = int(part.split("/")[0])  # 提取顶点索引
            if v_idx not in index_map:
                valid_face = False
                break
            face_indices.append(index_map[v_idx] - 1)  # 转换为0-based索引

        if valid_face and len(face_indices) >= 3:
            # 处理多边形面（拆分为三角形）
            for i in range(1, len(face_indices) - 1):
                triangle_array.append([face_indices[0], face_indices[i], face_indices[i + 1]])

    # 创建Open3D网格对象
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertex_array)
    mesh.triangles = o3d.utility.Vector3iVector(np.array(triangle_array, dtype=np.int32))

    return mesh

def calculate_average_neighbor_distance(pcd):
    """
    计算点云中每个点与其最近邻点的平均距离
    :param points: 点云数据，形状为 (N, 3) 的NumPy数组
    :return: 平均距离（标量）
    """
    # 构建KD树

    points = np.asarray(pcd.points)
    tree = KDTree(points)

    # 查询每个点的最近两个点（第一个是自身）
    distances, _ = tree.query(points, k=2)  # k=2表示包括自身

    # 提取最近邻点距离（排除自身）
    neighbor_distances = distances[:, 1]

    # 计算平均距离
    return np.mean(neighbor_distances)

#将一个三维网格（TriangleMesh）转换为点云（PointCloud）数据
def mesh2pcd(mesh):
    points = mesh.vertices # 从输入的网格 mesh 中提取所有顶点
    point_cloud = o3d.geometry.PointCloud() #创建一个新的点云对象 point_cloud
    point_cloud.points = points # 赋值
    return  point_cloud


def set_seed(seed=51):
    """
    Set the random seed for reproduce the results.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def estimate_normal(pcd, radius=0.06, max_nn=30):
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn))

#从一个或两个点云中提取 FPFH
#FPFH 是一种3D点云特征描述符，用于捕捉每个点的局部几何结构
#raw_src_pcd 和 raw_tgt_pcd：源点云和目标点云的原始点云数据。
#downsample：下采样尺寸，用于控制点云的密度。
#isdownsample：布尔值，指示是否对点云进行下采样
def extract_fpfh_features(raw_src_pcd, raw_tgt_pcd, downsample, isdownsample=False):
    # 获取源点云FPFH特征
    estimate_normal(raw_src_pcd, radius=downsample * 2) # 估计法线（计算 FPFH 特征的前提）
    #根据 isdownsample 参数决定是否对源点云进行下采样
    if isdownsample:
        src_pcd = raw_src_pcd.voxel_down_sample(downsample)
    else:
        src_pcd = raw_src_pcd
    src_keypts = np.array(src_pcd.points) #提取下采样后源点云的关键点坐标。
    #计算源点云的 FPFH 特征。这里使用了一个 KD 树搜索参数，指定了搜索半径和最大邻居数
    src_features = o3d.pipelines.registration.compute_fpfh_feature(src_pcd, o3d.geometry.KDTreeSearchParamHybrid(
        radius=downsample * 5, max_nn=100))
    #将 FPFH 特征转换为 NumPy 数组，转置，并进行归一化处理
    src_features = np.array(src_features.data).T
    src_features = src_features / (np.linalg.norm(src_features, axis=1, keepdims=True) + 1e-6)

    # 获取目标点云FPFH特征
    estimate_normal(raw_tgt_pcd, radius=downsample * 2)
    tgt_pcd = raw_tgt_pcd.voxel_down_sample(downsample)
    tgt_keypts = np.array(tgt_pcd.points)
    tgt_features = o3d.pipelines.registration.compute_fpfh_feature(tgt_pcd, o3d.geometry.KDTreeSearchParamHybrid(
        radius=downsample * 5, max_nn=100))
    tgt_features = np.array(tgt_features.data).T
    tgt_features = tgt_features / (np.linalg.norm(tgt_features, axis=1, keepdims=True) + 1e-6)

    # numpy数组转换为Tensor，并传输到GPU，增加一个batch维度
    return torch.from_numpy(src_keypts.astype(np.float32))[None], \
           torch.from_numpy(tgt_keypts.astype(np.float32))[None], \
           torch.from_numpy(src_features.astype(np.float32))[None], \
           torch.from_numpy(tgt_features.astype(np.float32))[None]

def sc2_matcher(raw_src_pcd, raw_tgt_pcd, matcher, downsample=0.05):
    """
    SC2 配准函数，输入为原始点云（numpy数组），返回 4x4 变换矩阵
    """

    # 提取 FPFH 特征和下采样点云
    src_pts, tgt_pts, src_features, tgt_features = extract_fpfh_features(raw_src_pcd, raw_tgt_pcd, downsample)

    # src_pts 和 tgt_pts是从高密度均匀点云中提取出来的 用于精配准
    pred_trans, pred_labels, src_keypts_corr, tgt_keypts_corr = matcher.estimator(src_pts, tgt_pts,
                                                                                  src_features,
                                                                                  tgt_features)

    # 转换变换矩阵为 numpy 格式
    if pred_trans is not None:
        sc2_trans = pred_trans.cpu().numpy().astype(np.float64).reshape(4, 4)
    else:
        sc2_trans = np.eye(4)  # 返回单位矩阵作为保底

    return sc2_trans

"""
    fsh 2025-05-20 
    增加综合计算点云匹配质量的函数，测试匹配质量
    综合计算点云匹配质量的函数
    参数：
    raw_src_pcd: 源点云（Open3D点云对象）
    raw_tgt_pcd: 目标点云（Open3D点云对象）
    r: 判定覆盖的搜索半径
    output_filename: 结果输出文件名

    返回：
    包含所有计算指标的字典
    """
def calculate_metrics(raw_src_pcd, raw_tgt_pcd, r):

    # 转换点云数据为numpy数组
    src_points = np.asarray(raw_src_pcd.points)
    tgt_points = np.asarray(raw_tgt_pcd.points)

    # 构建目标点云KDTree
    tgt_kdtree = spatial.KDTree(tgt_points)

    # 批量查询所有源点的最近邻距离
    distances, _ = tgt_kdtree.query(src_points, k=1)

    # 计算各项指标
    coverage = (distances <= r).mean() * 100  # 覆盖比例
    mse = np.mean(distances ** 2)  # 均方误差
    mae = np.mean(np.abs(distances))  # 平均绝对误差
    median_error = np.median(distances)  # 中位数误差
    max_distance = np.max(distances)  # 最大距离
    min_distance = np.min(distances)  # 最小距离

    # 构建结果字典
    metrics = {
        'search_radius': r,
        'coverage_percentage': coverage,
        'mse': mse,
        'mae': mae,
        'median_error': median_error,
        'max_distance': max_distance,
        'min_distance': min_distance
    }

    # 生成报告内容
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

    # 打印结果到控制台
    print(report)

    return metrics



def register(ter_mesh_path, src_mesh_path):
    tar_mesh = o3d.io.read_triangle_mesh(ter_mesh_path)
    src_mesh = o3d.io.read_triangle_mesh(src_mesh_path)

    # 计算法线
    tar_mesh.compute_vertex_normals()
    src_mesh.compute_vertex_normals()

    # 设置CUDA环境变量
    os.environ['CUDA_VISIBLE_DEVICES'] = "0"
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

    # 转换为点云
    raw_tgt_pcd = tar_mesh.sample_points_poisson_disk(number_of_points=20000)
    raw_src_pcd = src_mesh.sample_points_poisson_disk(number_of_points=10000)


    # 配准参数设置
    downsample = 0.1
    # fsh 2025-05-13 通过将所有点云纳入SC2考虑范围
    matcher = Matcher(
        inlier_threshold=0.1,
        num_node='all',
        use_mutual=True,
        d_thre=0.1,
        num_iterations=800,
        ratio=0.2,
        nms_radius=0.1,
        max_points=20000,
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
    # calculate_metrics(raw_src_pcd, raw_tgt_pcd, 0.1, ter_file_name + "SC2", output_filename="data/Scanner/result/metrics_result.txt")

    # ICP精配准
    icp_result = o3d.pipelines.registration.registration_icp(
        raw_src_pcd, raw_tgt_pcd, 0.05,
        np.identity(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=3000)
    )

    # 应用最终变换
    final_transformation = icp_result.transformation

    raw_src_pcd.transform(final_transformation)

    calculate_metrics(raw_src_pcd, raw_tgt_pcd, 0.1)

    src_mesh.transform(final_transformation)

    # 计算从 src 到 ter 的变换矩阵
    T_total = np.dot(final_transformation, sc2_transformation)

    # 计算从 ter 到 src 的变换矩阵
    T_ter_to_src = np.linalg.inv(T_total)

    # calculate_metrics(raw_src_pcd, raw_tgt_pcd, 0.1)
    print("配准变换矩阵（4x4），逆矩阵：")
    print(np.round(T_ter_to_src, 4))
    return T_total


