import open3d as o3d
import numpy as np
from sklearn.neighbors import KDTree


def keep_largest_connected_component(mesh):
    """
    保留网格中最大的连通组件

    参数:
    mesh: 输入的网格

    返回:
    只包含最大连通组件的新网格
    """
    try:
        # 计算连通组件
        triangle_clusters, cluster_n_triangles, cluster_area = (
            mesh.cluster_connected_triangles())

        # 将聚类结果转换为列表
        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        # 找到最大的连通组件
        largest_cluster_idx = cluster_n_triangles.argmax()

        # 创建掩码，只保留最大的连通组件
        triangles_to_remove = triangle_clusters != largest_cluster_idx

        # 创建新的网格并移除不属于最大连通组件的三角形
        largest_mesh = mesh.remove_triangles_by_mask(triangles_to_remove)

        # 检查是否成功创建了网格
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


def save_connected_components(mesh, base_filename, min_triangles=8000):
    """
    将网格中的各个连通组件分别保存为单独的文件

    参数:
    mesh: 输入的网格
    base_filename: 基础文件名（不包含扩展名）
    min_triangles: 最小三角形数量阈值，小于此值的组件将被忽略
    """
    try:
        # 计算连通组件
        triangle_clusters, cluster_n_triangles, cluster_area = (
            mesh.cluster_connected_triangles())

        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        print(f"\n发现 {len(cluster_n_triangles)} 个连通组件")

        saved_count = 0
        valid_components = []

        # 获取原始顶点和三角形数据
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)

        # 遍历所有组件
        for i in range(len(cluster_n_triangles)):
            if cluster_n_triangles[i] < min_triangles:
                print(f"跳过组件 {i}，三角形数量 {cluster_n_triangles[i]} 小于阈值 {min_triangles}")
                continue

            # 找到属于当前组件的三角形
            component_triangle_indices = np.where(triangle_clusters == i)[0]
            component_triangles = triangles[component_triangle_indices]  # 修复变量名

            # 找出这些三角形中使用的所有顶点
            used_vertices_indices = np.unique(component_triangles.flatten())
            used_vertices = vertices[used_vertices_indices]

            # 创建顶点索引映射
            vertex_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(used_vertices_indices)}

            # 重新映射三角形索引
            remapped_triangles = []
            for triangle in component_triangles:
                new_triangle = [vertex_mapping[triangle[0]],
                                vertex_mapping[triangle[1]],
                                vertex_mapping[triangle[2]]]
                remapped_triangles.append(new_triangle)

            remapped_triangles = np.array(remapped_triangles)

            # 创建新的网格对象
            component_mesh = o3d.geometry.TriangleMesh()
            component_mesh.vertices = o3d.utility.Vector3dVector(used_vertices)
            component_mesh.triangles = o3d.utility.Vector3iVector(remapped_triangles)
            component_mesh.compute_vertex_normals()

            # 生成文件名
            filename = f"{base_filename}_{saved_count + 1}.ply"
            o3d.io.write_triangle_mesh(filename, component_mesh)
            print(f"保存组件 {i} 到 {filename} ({len(component_mesh.triangles)} 个三角形)")
            saved_count += 1
            valid_components.append(component_mesh)

        print(f"成功保存 {saved_count} 个连通组件")
        return valid_components

    except Exception as e:
        print(f"保存连通组件时出错: {e}")
        import traceback
        traceback.print_exc()
        return []


def preprocess_and_find_extra_mesh(a_path, b_path, output_path, distance_threshold=0.5):
    """
    预处理两个模型（保留最大连通组件），然后找出A比B多的网格部分
    """

    try:
        # 读取两个PLY文件
        print("正在读取模型A...")
        mesh_a = o3d.io.read_triangle_mesh(a_path)
        print("正在读取模型B...")
        mesh_b = o3d.io.read_triangle_mesh(b_path)

        # 检查网格是否为空
        if len(mesh_a.vertices) == 0 or len(mesh_b.vertices) == 0:
            print("错误：读取的网格为空！")
            return

        print(f"预处理前 - 模型A: {len(mesh_a.vertices)} 个顶点, {len(mesh_a.triangles)} 个三角形")
        print(f"预处理前 - 模型B: {len(mesh_b.vertices)} 个顶点, {len(mesh_b.triangles)} 个三角形")

        # 预处理：分别保留各自最大的连通组件
        print("\n正在处理模型A的连通组件...")
        # mesh_a_largest = keep_largest_connected_component(mesh_a)
        mesh_a_largest = mesh_a

        print("\n正在处理模型B的连通组件...")
        # mesh_b_largest = keep_largest_connected_component(mesh_b)
        mesh_b_largest = mesh_b

        print(f"\n预处理后 - 模型A: {len(mesh_a_largest.vertices)} 个顶点, {len(mesh_a_largest.triangles)} 个三角形")
        print(f"预处理后 - 模型B: {len(mesh_b_largest.vertices)} 个顶点, {len(mesh_b_largest.triangles)} 个三角形")

        # 获取预处理后的顶点和三角形数据
        vertices_a = np.asarray(mesh_a_largest.vertices)
        triangles_a = np.asarray(mesh_a_largest.triangles)
        vertices_b = np.asarray(mesh_b_largest.vertices)

        # 为B模型的顶点构建KDTree
        print("\n正在构建KDTree...")
        tree_b = KDTree(vertices_b)

        # 找出A模型中不在B模型中的顶点
        print("正在查找差异顶点...")
        distances, indices = tree_b.query(vertices_a, k=1)
        different_vertices_mask = distances.flatten() > distance_threshold

        # 找出包含不同顶点的三角形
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
            # 保存空的网格作为结果
            empty_mesh = o3d.geometry.TriangleMesh()
            o3d.io.write_triangle_mesh(output_path, empty_mesh)
            print("已保存空网格")
            return

        # 找出差异三角形中使用的所有顶点
        used_vertices_indices = np.unique(different_triangles.flatten())
        used_vertices = vertices_a[used_vertices_indices]

        # 创建顶点索引映射
        vertex_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(used_vertices_indices)}

        # 重新映射三角形索引
        remapped_triangles = []
        for triangle in different_triangles:
            new_triangle = [vertex_mapping[triangle[0]],
                            vertex_mapping[triangle[1]],
                            vertex_mapping[triangle[2]]]
            remapped_triangles.append(new_triangle)

        remapped_triangles = np.array(remapped_triangles)

        # 创建新的网格对象
        print("正在创建输出网格...")
        result_mesh = o3d.geometry.TriangleMesh()
        result_mesh.vertices = o3d.utility.Vector3dVector(used_vertices)
        result_mesh.triangles = o3d.utility.Vector3iVector(remapped_triangles)

        # 计算顶点法线
        result_mesh.compute_vertex_normals()

        # 保存结果
        print(f"正在保存结果到 {output_path}...")
        o3d.io.write_triangle_mesh(output_path, result_mesh)

        print(f"最终结果: {len(used_vertices)} 个顶点, {len(remapped_triangles)} 个三角形")

        # 新增：将结果网格的各个连通组件分别保存
        print("\n=== 分离连通组件 ===")
        base_name = output_path.replace('.ply', '')  # 移除.ply扩展名
        save_connected_components(result_mesh, base_name)

        print("处理完成！")

    except Exception as e:
        print(f"处理过程中出错: {e}")
        import traceback
        traceback.print_exc()


def analyze_connected_components(file_path):
    """
    分析文件的连通组件情况
    """
    try:
        print(f"\n分析文件: {file_path}")
        mesh = o3d.io.read_triangle_mesh(file_path)

        if len(mesh.vertices) == 0:
            print("  网格为空！")
            return

        triangle_clusters, cluster_n_triangles, cluster_area = (
            mesh.cluster_connected_triangles())

        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        print(f"  总三角形数: {len(mesh.triangles)}")
        print(f"  连通组件数量: {len(cluster_n_triangles)}")

        for i, count in enumerate(cluster_n_triangles):
            print(f"  组件 {i}: {count} 个三角形")
    except Exception as e:
        print(f"分析连通组件时出错: {e}")


if __name__ == "__main__":
    # 使用示例
    a_file = "./gstest/004687_marker/004687_UpperJawmarker.ply"
    b_file = "./gstest/004687_marker/004687_UpperJaw.ply"
    output_file = "./gstest/004687_marker/marker.ply"

    # 可选：先分析两个文件的连通组件情况
    print("=== 连通组件分析 ===")
    analyze_connected_components(a_file)
    analyze_connected_components(b_file)

    print("\n=== 开始处理 ===")
    # 进行预处理和差异提取
    preprocess_and_find_extra_mesh(a_file, b_file, output_file)