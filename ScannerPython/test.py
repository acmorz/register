import numpy as np
from registration import register  # 从.pyd模块导入注册函数
import time

if __name__ == "__main__":
    # 输入文件路径
    src_mesh_path = "F:\\demo1.9\\dev\\database\\Adin_R\\scannerHead\\D45 Scan8mm.stl"   # 扫描头
    ter_mesh_path = r"F:\Data\7_16\001309_marker\registration_results\original_merged_mesh.ply" 

    total_start = time.time()
    try:
        # 执行配准并获取变换矩阵
        transformation = register(src_mesh_path, ter_mesh_path)

        # 打印结果
        print("配准变换矩阵（4x4）：")
        print(np.round(transformation, 4))

        total_end = time.time()
        total_elapsed = total_end - total_start
        print(f"配准全流程总耗时：{total_elapsed:.4f}秒")

    except Exception as e:
        print(f"配准过程发生错误：{str(e)}")