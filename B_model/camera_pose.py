import torch
import torch.nn as nn


class LearnableCameraPose(nn.Module):
    def __init__(self,
                 train_c2w,
                 device,
                 rot_init_noise=0.0,
                 trans_init_noise=0.0,
                 anchor_camera_ids=None,
                 reference_c2w=None):
        super(LearnableCameraPose, self).__init__()
        base_c2w = torch.as_tensor(train_c2w, dtype=torch.float32, device=device)
        base_w2c = torch.linalg.inv(base_c2w)
        self.register_buffer("base_w2c", base_w2c)
        if reference_c2w is None:
            reference_c2w = base_c2w
        reference_c2w = torch.as_tensor(reference_c2w, dtype=torch.float32, device=device)
        self.register_buffer("reference_c2w", reference_c2w)

        n_cams = int(base_w2c.shape[0])
        if anchor_camera_ids is None:
            anchor_camera_ids = torch.empty(0, dtype=torch.long, device=device)
        else:
            anchor_camera_ids = torch.as_tensor(anchor_camera_ids, dtype=torch.long, device=device)
            anchor_camera_ids = anchor_camera_ids[(anchor_camera_ids >= 0) & (anchor_camera_ids < n_cams)]
            anchor_camera_ids = torch.unique(anchor_camera_ids, sorted=True)
        anchor_camera_mask = torch.zeros(n_cams, dtype=torch.bool, device=device)
        if anchor_camera_ids.numel() > 0:
            anchor_camera_mask[anchor_camera_ids] = True
        self.register_buffer("anchor_camera_ids", anchor_camera_ids)
        self.register_buffer("anchor_camera_mask", anchor_camera_mask)

        self.cam_trans_delta = nn.Parameter(torch.zeros(n_cams, 3, device=device))
        self.cam_rot_delta = nn.Parameter(torch.zeros(n_cams, 3, device=device))
        with torch.no_grad():
            if trans_init_noise > 0.0:
                self.cam_trans_delta.normal_(mean=0.0, std=trans_init_noise)
            if rot_init_noise > 0.0:
                self.cam_rot_delta.normal_(mean=0.0, std=rot_init_noise)
            if self.anchor_camera_ids.numel() > 0:
                self.cam_trans_delta[self.anchor_camera_ids] = 0.0
                self.cam_rot_delta[self.anchor_camera_ids] = 0.0
        if self.anchor_camera_ids.numel() > 0:
            self.cam_trans_delta.register_hook(self.zero_anchor_grad)
            self.cam_rot_delta.register_hook(self.zero_anchor_grad)

    def zero_anchor_grad(self, grad):
        grad = grad.clone()
        grad[self.anchor_camera_ids] = 0.0
        return grad

    def forward(self, cam_ids, cam_points):
        c2w = self.adjusted_c2w(cam_ids)
        ones = torch.ones_like(cam_points[..., :1])
        cam_points_hom = torch.cat([cam_points, ones], dim=-1)
        world_points = (cam_points_hom.unsqueeze(-2) @ c2w.transpose(-2, -1)).squeeze(-2)[..., :3]
        world_origins = c2w[..., :3, 3]
        rays_d = world_points - world_origins
        rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True).clamp_min(1e-8)
        return rays_d, world_origins

    def adjusted_c2w(self, cam_ids=None):
        if cam_ids is None:
            base_w2c = self.base_w2c
            tau = torch.cat([self.cam_trans_delta, self.cam_rot_delta], dim=-1)
            anchor_mask = self.anchor_camera_mask
        else:
            base_w2c = self.base_w2c[cam_ids]
            tau = torch.cat([self.cam_trans_delta[cam_ids], self.cam_rot_delta[cam_ids]], dim=-1)
            anchor_mask = self.anchor_camera_mask[cam_ids]
        if anchor_mask.any():
            tau = torch.where(anchor_mask[..., None], torch.zeros_like(tau), tau)
        adjusted_w2c = self.se3_exp(tau) @ base_w2c
        adjusted_c2w = torch.linalg.inv(adjusted_w2c)
        if anchor_mask.any():
            if cam_ids is None:
                reference_c2w = self.reference_c2w
            else:
                reference_c2w = self.reference_c2w[cam_ids]
            adjusted_c2w = torch.where(anchor_mask[..., None, None], reference_c2w, adjusted_c2w)
        return adjusted_c2w

    def se3_exp(self, tau):
        rho = tau[..., :3]
        theta = tau[..., 3:]
        rot = self.so3_exp(theta)
        trans = (self.v_matrix(theta) @ rho.unsqueeze(-1)).squeeze(-1)

        eye = torch.eye(4, device=tau.device, dtype=tau.dtype).expand(tau.shape[:-1] + (4, 4)).clone()
        eye[..., :3, :3] = rot
        eye[..., :3, 3] = trans
        return eye

    def so3_exp(self, theta):
        angle = torch.norm(theta, dim=-1, keepdim=True).clamp_min(1e-8)
        w = self.skew_sym_mat(theta)
        w2 = w @ w
        eye = torch.eye(3, device=theta.device, dtype=theta.dtype).expand(theta.shape[:-1] + (3, 3))
        angle_mat = angle[..., None]
        a = torch.sin(angle_mat) / angle_mat
        b = (1.0 - torch.cos(angle_mat)) / (angle_mat ** 2)
        small = (angle[..., None] < 1e-5)
        rot_small = eye + w + 0.5 * w2
        rot = eye + a * w + b * w2
        return torch.where(small, rot_small, rot)

    def v_matrix(self, theta):
        angle = torch.norm(theta, dim=-1, keepdim=True).clamp_min(1e-8)
        w = self.skew_sym_mat(theta)
        w2 = w @ w
        eye = torch.eye(3, device=theta.device, dtype=theta.dtype).expand(theta.shape[:-1] + (3, 3))
        angle_mat = angle[..., None]
        b = (1.0 - torch.cos(angle_mat)) / (angle_mat ** 2)
        c = (angle_mat - torch.sin(angle_mat)) / (angle_mat ** 3)
        small = (angle[..., None] < 1e-5)
        v_small = eye + 0.5 * w + (1.0 / 6.0) * w2
        v = eye + b * w + c * w2
        return torch.where(small, v_small, v)

    def skew_sym_mat(self, x):
        mat = torch.zeros(x.shape[:-1] + (3, 3), device=x.device, dtype=x.dtype)
        mat[..., 0, 1] = -x[..., 2]
        mat[..., 0, 2] = x[..., 1]
        mat[..., 1, 0] = x[..., 2]
        mat[..., 1, 2] = -x[..., 0]
        mat[..., 2, 0] = -x[..., 1]
        mat[..., 2, 1] = x[..., 0]
        return mat
