import numpy as np
from registration_gpu import register  
import time

if __name__ == "__main__":
    # 输入文件路径
    src_mesh_path = r"data/Scan D45 6mm.stl"   # 扫描头
    ter_mesh_path = r"data/data_wei.stl"   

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