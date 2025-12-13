import torch
import numpy as np
import torch.cuda.amp as amp  # 混合精度加速

def integrate_trans(R, t):
    """Integrate SE3 transformations from R and t（适配CUDA 12.1）"""
    if len(R.shape) == 3:
        if isinstance(R, torch.Tensor):
            trans = torch.eye(4)[None].repeat(R.shape[0], 1, 1).to(R.device, dtype=torch.float32)
        else:
            trans = np.eye(4)[None]
        trans[:, :3, :3] = R
        trans[:, :3, 3:4] = t.view([-1, 3, 1])
    else:
        if isinstance(R, torch.Tensor):
            trans = torch.eye(4).to(R.device, dtype=torch.float32)
        else:
            trans = np.eye(4)
        trans[:3, :3] = R
        trans[:3, 3:4] = t
    return trans

def rigid_transform_3d(A, B, weights=None, weight_threshold=0):
    """GPU版3D刚体变换求解（适配CUDA 12.1 + PyTorch 2.2.0）"""
    bs = A.shape[0]
    device = A.device  # 自动适配设备
    # 强制所有张量为float32，避免CUDA 12.1半精度SVD错误
    A = A.to(dtype=torch.float32)
    B = B.to(dtype=torch.float32)
    
    if weights is None:
        weights = torch.ones_like(A[:, :, 0], device=device, dtype=torch.float32)
    else:
        weights = weights.to(dtype=torch.float32)
    weights[weights < weight_threshold] = 0

    weights_tensor = weights[:, :, None]
    weight_sum = torch.sum(weights, dim=1, keepdim=True)[:, :, None]
    # 质心计算（GPU执行）
    centroid_A = torch.sum(A * weights_tensor, dim=1, keepdim=True) / (weight_sum + 1e-6)
    centroid_B = torch.sum(B * weights_tensor, dim=1, keepdim=True) / (weight_sum + 1e-6)

    Am = A - centroid_A
    Bm = B - centroid_B

    # 协方差矩阵（GPU执行）
    Weight = torch.diag_embed(weights)
    H = Am.permute(0, 2, 1) @ Weight @ Bm

    # SVD求解（CUDA 12.1兼容，强制float32）
    U, S, Vt = torch.linalg.svd(H, full_matrices=False)  # PyTorch 2.2.0推荐API
    delta_UV = torch.det(Vt @ U.permute(0, 2, 1))
    eye = torch.eye(3)[None, :, :].repeat(bs, 1, 1).to(device, dtype=torch.float32)
    eye[:, -1, -1] = delta_UV
    R = Vt @ eye @ U.permute(0, 2, 1)
    t = centroid_B.permute(0,2,1) - R @ centroid_A.permute(0,2,1)
    
    return integrate_trans(R, t)

def transform(pts, trans):
    """GPU版SE3变换（适配CUDA 12.1）"""
    pts = pts.to(dtype=torch.float32)
    trans = trans.to(dtype=torch.float32)
    if len(pts.shape) == 3:
        trans_pts = trans[:, :3, :3] @ pts.permute(0,2,1) + trans[:, :3, 3:4]
        return trans_pts.permute(0,2,1)
    else:
        trans_pts = trans[:3, :3] @ pts.T + trans[:3, 3:4]
        return trans_pts.T

class Matcher():
    def __init__(self,
                 inlier_threshold=0.10,
                 num_node='all',
                 use_mutual=True,
                 d_thre=0.1,
                 num_iterations=10,
                 ratio=0.2,
                 nms_radius=0.1,
                 max_points=8000,
                 k1=30,
                 k2=20,
                 select_scene=None,
                 device=None):
        self.inlier_threshold = inlier_threshold
        self.num_node = num_node
        self.use_mutual = use_mutual
        self.d_thre = d_thre
        self.num_iterations = num_iterations
        self.ratio = ratio
        self.max_points = max_points
        self.nms_radius = nms_radius
        self.k1 = k1
        self.k2 = k2
        # 设备自动适配（优先CUDA 12.1）
        self.device = device if device else (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))
        self.scaler = amp.GradScaler(enabled=False)  # CUDA 12.1关闭混合精度避免兼容问题

    def pick_seeds(self, dists, scores, R, max_num):
        """GPU版种子点选择（适配CUDA 12.1）"""
        assert scores.shape[0] == 1
        scores = scores.to(dtype=torch.float32)
        dists = dists.to(dtype=torch.float32)
        score_relation = scores.T >= scores
        score_relation = score_relation.bool() | (dists[0] >= R).bool()
        is_local_max = score_relation.min(-1)[0].float()
        score_local_max = scores * is_local_max
        sorted_score = torch.argsort(score_local_max, dim=1, descending=True)
        return sorted_score[:, 0: max_num].detach()

    def cal_seed_trans(self, seeds, SC2_measure, src_keypts, tgt_keypts):
        """GPU版种子点变换计算（适配CUDA 12.1）"""
        bs, num_corr, num_channels = SC2_measure.shape[0], SC2_measure.shape[1], SC2_measure.shape[2]
        k1 = self.k1 if self.k1 < num_channels else 4
        k2 = self.k2 if self.k2 < num_channels else 4

        # 强制所有张量为float32
        SC2_measure = SC2_measure.to(dtype=torch.float32)
        src_keypts = src_keypts.to(dtype=torch.float32)
        tgt_keypts = tgt_keypts.to(dtype=torch.float32)

        # 第一阶段采样
        sorted_score = torch.argsort(SC2_measure, dim=2, descending=True)
        knn_idx = sorted_score[:, :, 0: k1]
        idx_tmp = knn_idx.contiguous().view([bs, -1])[:, :, None].expand(-1, -1, 3)

        # 局部SC2计算
        src_knn = src_keypts.gather(dim=1, index=idx_tmp).view([bs, -1, k1, 3])
        tgt_knn = tgt_keypts.gather(dim=1, index=idx_tmp).view([bs, -1, k1, 3])
        src_dist = torch.norm(src_knn[:, :, :, None, :] - src_knn[:, :, None, :, :], dim=-1)
        tgt_dist = torch.norm(tgt_knn[:, :, :, None, :] - tgt_knn[:, :, None, :, :], dim=-1)
        cross_dist = torch.abs(src_dist - tgt_dist)
        local_hard_SC_measure = (cross_dist < self.d_thre).float()
        local_SC2_measure = torch.matmul(local_hard_SC_measure[:, :, :1, :], local_hard_SC_measure)

        # 第二阶段采样
        sorted_score = torch.argsort(local_SC2_measure, dim=3, descending=True)
        knn_idx_fine = sorted_score[:, :, :, 0: k2]
        num = knn_idx_fine.shape[1]
        knn_idx_fine = knn_idx_fine.contiguous().view([bs, num, -1])[:, :, :, None].expand(-1, -1, -1, 3)
        
        src_knn_fine = src_knn.gather(dim=2, index=knn_idx_fine).view([bs, -1, k2, 3])
        tgt_knn_fine = tgt_knn.gather(dim=2, index=knn_idx_fine).view([bs, -1, k2, 3])

        # 软SC2矩阵
        src_dist = torch.norm(src_knn_fine[:, :, :, None, :] - src_knn_fine[:, :, None, :, :], dim=-1)
        tgt_dist = torch.norm(tgt_knn_fine[:, :, :, None, :] - tgt_knn_fine[:, :, None, :, :], dim=-1)
        cross_dist = torch.abs(src_dist - tgt_dist)
        local_hard_measure = (cross_dist < self.d_thre * 2).float()
        local_SC2_measure = torch.matmul(local_hard_measure, local_hard_measure) / k2
        local_SC_measure = torch.clamp(1 - cross_dist ** 2 / self.d_thre ** 2, min=0)
        local_SC2_measure = local_SC_measure.view([-1, k2, k2])

        # 幂迭代求主特征向量
        local_SC2_measure[:, torch.arange(local_SC2_measure.shape[1]), torch.arange(local_SC2_measure.shape[1])] = 0
        total_weight = self.cal_leading_eigenvector(local_SC2_measure, method='power')
        total_weight = total_weight.view([bs, -1, k2])
        total_weight = total_weight / (torch.sum(total_weight, dim=-1, keepdim=True) + 1e-6)

        # 加权SVD求变换
        total_weight = total_weight.view([-1, k2])
        src_knn = src_knn_fine.view([-1, k2, 3])
        tgt_knn = tgt_knn_fine.view([-1, k2, 3])
        seedwise_trans = rigid_transform_3d(src_knn, tgt_knn, total_weight)
        seedwise_trans = seedwise_trans.view([bs, -1, 4, 4])

        # 选择最优变换
        pred_position = torch.einsum('bsnm,bmk->bsnk', seedwise_trans[:, :, :3, :3],
                                     src_keypts.permute(0, 2, 1)) + seedwise_trans[:, :, :3, 3:4]
        pred_position = pred_position.permute(0, 1, 3, 2)
        L2_dis = torch.norm(pred_position - tgt_keypts[:, None, :, :], dim=-1)
        seedwise_fitness = torch.sum((L2_dis < self.inlier_threshold).float(), dim=-1)
        batch_best_guess = seedwise_fitness.argmax(dim=1)
        final_trans = seedwise_trans.gather(dim=1,
                                           index=batch_best_guess[:, None, None, None].expand(-1, -1, 4, 4)).squeeze(1)

        return final_trans

    def cal_leading_eigenvector(self, M, method='power'):
        """GPU版主特征向量计算（适配CUDA 12.1）"""
        M = M.to(dtype=torch.float32)
        if method == 'power':
            leading_eig = torch.ones_like(M[:, :, 0:1], device=self.device, dtype=torch.float32)
            leading_eig_last = leading_eig
            for i in range(self.num_iterations):
                leading_eig = torch.bmm(M, leading_eig)
                leading_eig = leading_eig / (torch.norm(leading_eig, dim=1, keepdim=True) + 1e-6)
                if torch.allclose(leading_eig, leading_eig_last, atol=1e-4):
                    break
                leading_eig_last = leading_eig
            return leading_eig.squeeze(-1)
        elif method == 'eig':
            e, v = torch.linalg.eigh(M)  # PyTorch 2.2.0推荐API
            return v[:, :, -1]
        else:
            exit(-1)

    def cal_confidence(self, M, leading_eig, method='eig_value'):
        """GPU版置信度计算（适配CUDA 12.1）"""
        M = M.to(dtype=torch.float32)
        leading_eig = leading_eig.to(dtype=torch.float32)
        if method == 'eig_value':
            max_eig_value = (leading_eig[:, None, :] @ M @ leading_eig[:, :, None]) / (
                        leading_eig[:, None, :] @ leading_eig[:, :, None])
            return max_eig_value.squeeze(-1)
        elif method == 'eig_value_ratio':
            max_eig_value = (leading_eig[:, None, :] @ M @ leading_eig[:, :, None]) / (
                        leading_eig[:, None, :] @ leading_eig[:, :, None])
            B = M - max_eig_value * leading_eig[:, :, None] @ leading_eig[:, None, :]
            solution = torch.ones_like(B[:, :, 0:1], device=self.device, dtype=torch.float32)
            for i in range(self.num_iterations):
                solution = torch.bmm(B, solution)
                solution = solution / (torch.norm(solution, dim=1, keepdim=True) + 1e-6)
            solution = solution.squeeze(-1)
            second_eig_value = (solution[:, None, :] @ B @ solution[:, :, None]) / (
                        solution[:, None, :] @ solution[:, :, None])
            return max_eig_value / second_eig_value
        elif method == 'xMx':
            confidence = leading_eig[:, None, :] @ M @ leading_eig[:, :, None]
            return confidence.squeeze(-1) / M.shape[1]

    def post_refinement(self, initial_trans, src_keypts, tgt_keypts, it_num):
        """GPU版后优化（适配CUDA 12.1）"""
        assert initial_trans.shape[0] == 1
        initial_trans = initial_trans.to(dtype=torch.float32)
        src_keypts = src_keypts.to(dtype=torch.float32)
        tgt_keypts = tgt_keypts.to(dtype=torch.float32)
        
        inlier_threshold_list = [0.10] * it_num if self.inlier_threshold == 0.10 else [1.2] * it_num
        previous_inlier_num = 0

        for inlier_threshold in inlier_threshold_list:
            warped_src_keypts = transform(src_keypts, initial_trans)
            L2_dis = torch.norm(warped_src_keypts - tgt_keypts, dim=-1)
            pred_inlier = (L2_dis < inlier_threshold)[0]
            inlier_num = torch.sum(pred_inlier)
            
            if abs(int(inlier_num - previous_inlier_num)) < 1:
                break
            previous_inlier_num = inlier_num

            weights = 1 / (1 + (L2_dis / inlier_threshold) ** 2)[:, pred_inlier]
            initial_trans = rigid_transform_3d(
                A=src_keypts[:, pred_inlier, :],
                B=tgt_keypts[:, pred_inlier, :],
                weights=weights
            )
        return initial_trans

    def match_pair(self, src_keypts, tgt_keypts, src_features, tgt_features):
        """GPU版特征匹配（适配CUDA 12.1）"""
        # 强制单精度
        src_keypts = src_keypts.to(dtype=torch.float32)
        tgt_keypts = tgt_keypts.to(dtype=torch.float32)
        src_features = src_features.to(dtype=torch.float32)
        tgt_features = tgt_features.to(dtype=torch.float32)

        N_src = src_features.shape[1]
        N_tgt = tgt_features.shape[1]

        # 采样节点（GPU执行）
        if self.num_node == 'all':
            src_sel_ind = torch.arange(N_src, device=self.device)
            tgt_sel_ind = torch.arange(N_tgt, device=self.device)
        else:
            src_sel_ind = torch.randperm(N_src, device=self.device)[:self.num_node]
            tgt_sel_ind = torch.randperm(N_tgt, device=self.device)[:self.num_node]

        src_desc = src_features[:, src_sel_ind, :]
        tgt_desc = tgt_features[:, tgt_sel_ind, :]
        src_keypts = src_keypts[:, src_sel_ind, :]
        tgt_keypts = tgt_keypts[:, tgt_sel_ind, :]

        # 特征匹配（GPU执行）
        distance = torch.sqrt(2 - 2 * (src_desc[0] @ tgt_desc[0].T) + 1e-6).unsqueeze(0)
        source_idx = torch.argmin(distance[0], dim=1)
        corr = torch.cat([torch.arange(source_idx.shape[0], device=self.device)[:, None], source_idx[:, None]], dim=-1)

        src_keypts_corr = src_keypts[:, corr[:, 0]]
        tgt_keypts_corr = tgt_keypts[:, corr[:, 1]]

        return src_keypts_corr, tgt_keypts_corr

    def SC2_PCR(self, src_keypts, tgt_keypts):
        """GPU版SC2-PCR配准（适配CUDA 12.1）"""
        bs, num_corr = src_keypts.shape[0], tgt_keypts.shape[1]

        # 下采样（GPU执行）
        if num_corr > self.max_points:
            src_keypts = src_keypts[:, :self.max_points, :]
            tgt_keypts = tgt_keypts[:, :self.max_points, :]
            num_corr = self.max_points

        # 强制单精度
        src_keypts = src_keypts.to(dtype=torch.float32)
        tgt_keypts = tgt_keypts.to(dtype=torch.float32)
        
        # 距离矩阵计算（GPU执行）
        src_dist = torch.norm(src_keypts[:, :, None, :] - src_keypts[:, None, :, :], dim=-1)
        target_dist = torch.norm(tgt_keypts[:, :, None, :] - tgt_keypts[:, None, :, :], dim=-1)
        cross_dist = torch.abs(src_dist - target_dist)

        # 一阶SC度量
        SC_measure = torch.clamp(1.0 - cross_dist ** 2 / self.d_thre ** 2, min=0)
        hard_SC_measure = (cross_dist < self.d_thre).float()

        # 种子点选择
        confidence = self.cal_leading_eigenvector(SC_measure, method='power')
        seeds = self.pick_seeds(src_dist, confidence, R=self.nms_radius, max_num=int(num_corr * self.ratio))

        # 二阶SC度量
        SC2_dist_thre = self.d_thre / 2
        hard_SC_measure_tight = (cross_dist < SC2_dist_thre).float()
        seed_hard_SC_measure = hard_SC_measure.gather(dim=1,
                                index=seeds[:, :, None].expand(-1, -1, num_corr))
        seed_hard_SC_measure_tight = hard_SC_measure_tight.gather(dim=1,
                                            index=seeds[:, :, None].expand(-1, -1, num_corr))
        SC2_measure = torch.matmul(seed_hard_SC_measure_tight, hard_SC_measure_tight) * seed_hard_SC_measure

        # 种子点变换计算 + 后优化
        final_trans = self.cal_seed_trans(seeds, SC2_measure, src_keypts, tgt_keypts)
        final_trans = self.post_refinement(final_trans, src_keypts, tgt_keypts, 20)

        return final_trans

    def estimator(self, src_keypts, tgt_keypts, src_features, tgt_features):
        """GPU版配准主入口（适配CUDA 12.1）"""
        # 强制张量迁移到GPU并转为float32
        src_keypts = src_keypts.to(self.device, dtype=torch.float32)
        tgt_keypts = tgt_keypts.to(self.device, dtype=torch.float32)
        src_features = src_features.to(self.device, dtype=torch.float32)
        tgt_features = tgt_features.to(self.device, dtype=torch.float32)

        # 特征匹配 + SC2-PCR配准
        src_keypts_corr, tgt_keypts_corr = self.match_pair(src_keypts, tgt_keypts, src_features, tgt_features)
        pred_trans = self.SC2_PCR(src_keypts_corr, tgt_keypts_corr)

        # 计算内点标签
        frag1_warp = transform(src_keypts_corr, pred_trans)
        distance = torch.norm(frag1_warp - tgt_keypts_corr, dim=-1)
        pred_labels = (distance < self.inlier_threshold).float()

        # 结果回CPU（便于后续Open3D处理）
        pred_trans = pred_trans.cpu()
        pred_labels = pred_labels.cpu()
        src_keypts_corr = src_keypts_corr.cpu()
        tgt_keypts_corr = tgt_keypts_corr.cpu()

        return pred_trans, pred_labels, src_keypts_corr, tgt_keypts_corr