"""Approach A's correction as one batched solve on the GPU, for running live (no feature matching, no ICP).

Unknowns per frame: each view's log-scale a + b x + c y. Rows, all in log depth, Huber-weighted every iteration:
  overlap  view i's points seen by view j of another fisheye: log z_ij = log (s_j d_j)
  floor    points near the known floor plane lie on it
  oak      an OAK point against the view's depth where it projects
Weights and priors as in mcf.align.solve_scales. Calibration (K, mounts, valid masks) is fixed: build LiveSolver once.
The OAK poses are taken as given: re-registering them per frame against these depths made them worse (README).
"""

import math

import torch


class LiveSolver:
    def __init__(self, K, T, valid, group, oak_K, oak_T, floor, n_samples=1500, oak_step=4, dev="cuda",
                 w_oak=1.0, w_overlap=0.5, w_floor=0.3, w_prior=(0.05, 0.5, 0.5), huber=0.05):
        """K (V,4) fx fy cx cy; T (V,4,4) base_from_view; valid (V,H,W); group (V,) fisheye index; oak_K (O,4);
        oak_T (O,4,4) base_from_oak (assign .oak_T when an OAK moves); floor (normal, d) with n.P + d = 0 in base, or None."""
        t = lambda a, d=torch.float32: torch.as_tensor(a, dtype=d, device=dev)
        self.dev, self.K, self.T, self.valid, self.oak_K, self.oak_T = dev, t(K), t(T), t(valid, torch.bool), t(oak_K), t(oak_T)
        self.V, self.H, self.W = self.valid.shape
        g = t(group, torch.long)
        self.floor = None if floor is None else (t(floor[0]), float(floor[1]))
        self.w = (w_oak, w_overlap, w_floor)
        self.w_prior = t(w_prior) * 1e3 / self.V
        self.huber, self.oak_step = huber, oak_step
        s = max(1, int(math.sqrt(self.H * self.W / n_samples)))
        v, u = torch.meshgrid(torch.arange(s // 2, self.H, s, device=dev), torch.arange(s // 2, self.W, s, device=dev), indexing="ij")
        self.u, self.v = u.reshape(-1), v.reshape(-1)
        self.sx, self.sy = self._xy(self.u, self.v)
        self.X = torch.stack([torch.ones_like(self.sx), self.sx, self.sy], -1).float()  # (N,3)
        self.XX = (self.X[:, :, None] * self.X[:, None]).view(-1, 9)
        k = self.K[:, None]
        self.ray = torch.stack([(self.u[None] - k[..., 2]) / k[..., 0], (self.v[None] - k[..., 3]) / k[..., 1],
                                torch.ones(self.V, len(self.u), device=dev)], -1)  # (V,N,3), z = 1
        # (j, i): view j can see some point on view i's rays, another fisheye. Fixed by the calibration
        seen = torch.zeros(self.V, self.V, dtype=torch.bool, device=dev)
        for r in (0.3, 0.6, 1.2, 2.5, 5.0, 10.0, 50.0):
            P = r * self.ray @ self.T[:, :3, :3].mT + self.T[:, None, :3, 3]
            _, pix, ins = self._project(P)
            seen |= (ins & torch.gather(self.valid.reshape(self.V, -1), 1, pix.view(self.V, -1)).view_as(pix)
                     & self.valid[:, self.v, self.u][None]).any(-1)
        self.j, self.i = torch.nonzero(seen & (g[:, None] != g[None]), as_tuple=True)
        self.gy, self.gx = torch.meshgrid(torch.linspace(-1, 1, self.H, device=dev), torch.linspace(-1, 1, self.W, device=dev), indexing="ij")

    def _xy(self, u, v):
        return 2 * u / (self.W - 1) - 1, 2 * v / (self.H - 1) - 1

    def _project(self, P):
        """Base points (...,3) into every view: camera coordinates, pixel index and inside mask, each (V,...)."""
        R, c = self.T[:, :3, :3], self.T[:, :3, 3]
        shape = P.shape[:-1]
        q = (P.reshape(1, -1, 3) - c[:, None]) @ R
        pix, ok = self._pixel(q, self.K)
        return q.view(self.V, *shape, 3), pix.view(self.V, *shape), ok.view(self.V, *shape)

    def _pixel(self, q, K):
        """View points (B,N,3) with intrinsics (B,4): nearest pixel index and inside mask, (B,N)."""
        z = q[..., 2].clamp(min=1e-6)
        u = torch.round(K[:, None, 0] * q[..., 0] / z + K[:, None, 2])
        v = torch.round(K[:, None, 1] * q[..., 1] / z + K[:, None, 3])
        ok = (q[..., 2] > 0.05) & (u >= 0) & (u < self.W) & (v >= 0) & (v < self.H)
        return (v.clamp(0, self.H - 1) * self.W + u.clamp(0, self.W - 1)).long(), ok

    def _huber(self, r, w, ok):
        return torch.where(ok, w * (self.huber / r.abs().clamp(min=1e-9)).clamp(max=1.0), torch.zeros_like(r))

    def solve(self, depth, oak_depth, p=None, iters=8):
        """depth (V,H,W) predicted z-depth (0 = none), oak_depth: per OAK (h,w) metres. p: the last frame's result (start and
        prior). Returns p (V,3)."""
        V = self.V
        p = torch.zeros(V, 3, device=self.dev) if p is None else p
        p0, good = p, self.valid & (depth > 0.05) & (depth < 100)
        flat, fgood = depth.reshape(V, -1), good.reshape(V, -1)
        d, dok = depth[:, self.v, self.u], good[:, self.v, self.u]
        X = self.X
        # OAK points don't move: their view pixels and log ratios are fixed
        Q = []
        for K, T, z in zip(self.oak_K, self.oak_T, oak_depth):
            z = z[::self.oak_step, ::self.oak_step]
            b, a = torch.meshgrid(torch.arange(z.shape[0], device=self.dev), torch.arange(z.shape[1], device=self.dev), indexing="ij")
            z = torch.where((z > 0.1) & (z < 6.0), z, torch.full_like(z, float("nan")))
            q = torch.stack([(a * self.oak_step - K[2]) / K[0] * z, (b * self.oak_step - K[3]) / K[1] * z, z], -1)
            Q.append(q.view(-1, 3) @ T[:3, :3].T + T[:3, 3])
        if Q:
            Q = torch.cat(Q)
            q, pix, ins = self._project(torch.nan_to_num(Q))
            oak_ok = ins & torch.gather(fgood, 1, pix) & torch.isfinite(Q[:, 0])
            oak_ok &= oak_ok.sum(-1, keepdim=True) >= 30
            xo, yo = self._xy(pix % self.W, pix // self.W)
            Xo = torch.stack([torch.ones_like(xo), xo, yo], -1)
            to = torch.log(q[..., 2].clamp(min=1e-6)) - torch.log(torch.gather(flat, 1, pix).clamp(min=1e-6))
            seen_by = torch.nonzero(oak_ok)[:, 0]  # only the (view, point) pairs that see each other
            Xo, to = Xo[oak_ok], to[oak_ok]
            XXo = (Xo[:, :, None] * Xo[:, None]).view(-1, 9)

        for it in range(iters):
            Hp, gp = torch.zeros(V, V, 3, 3, device=self.dev), torch.zeros(V, 3, device=self.dev)
            li = p @ X.T  # (V,N) current log-scale at the samples
            P = (self.ray * (d * torch.exp(li))[..., None]) @ self.T[:, :3, :3].mT + self.T[:, None, :3, 3]

            # overlap, per view pair (j sees i's points): (M,N)
            j, i = self.j, self.i
            q = (P[i] - self.T[j, None, :3, 3]) @ self.T[j, :3, :3]
            pix, ins = self._pixel(q, self.K[j])
            at = j[:, None] * (self.H * self.W) + pix
            dj = flat.view(-1)[at]
            ok = ins & fgood.view(-1)[at] & dok[i]
            xj, yj = self._xy(pix % self.W, pix // self.W)
            Xj = torch.stack([torch.ones_like(xj), xj, yj], -1)
            t = torch.log(q[..., 2].clamp(min=1e-6)) - torch.log(dj.clamp(min=1e-6))
            ok &= ok.sum(-1, keepdim=True) >= 30
            w = self._huber(t - (Xj * p[j, None]).sum(-1), self.w[1], ok)
            tgt = torch.where(ok, li[i] - t, torch.zeros_like(t))  # log s_i - log s_j = tgt
            wXj, wt = w[..., None] * Xj, w * tgt
            Hp.index_put_((j, j), wXj.mT @ Xj, accumulate=True)
            Hp.index_put_((i, i), torch.einsum("mn,nc->mc", w, self.XX).view(-1, 3, 3), accumulate=True)
            C = wXj.mT @ X
            Hp.index_put_((j, i), -C, accumulate=True)
            Hp.index_put_((i, j), -C.mT, accumulate=True)
            gp.index_add_(0, i, wt @ X)
            gp.index_add_(0, j, -torch.einsum("mna,mn->ma", wXj, tgt))

            if self.floor is not None:
                nf, df = self.floor
                r = self.ray @ self.T[:, :3, :3].mT @ nf
                tz = -(self.T[:, :3, 3] @ nf + df)[:, None] / torch.where(r.abs() > 1e-6, r, torch.full_like(r, 1e9))
                ok = dok & ((P @ nf + df).abs() < 0.08) & (tz > 0.1) & (tz < 6)
                ok &= ok.sum(-1, keepdim=True) >= 30
                t = torch.log(tz.clamp(min=1e-6)) - torch.log(d.clamp(min=1e-6))
                w = self._huber(li - t, self.w[2], ok)
                Hp[range(V), range(V)] += torch.einsum("in,na,nb->iab", w, X, X)
                gp += torch.einsum("in,na->ia", torch.where(ok, w * t, torch.zeros_like(t)), X)

            if len(Q):
                r = to - (Xo * p[seen_by]).sum(-1)
                w = self._huber(r, self.w[0], r.abs() < (0.5 if it < 3 else 0.25))
                diag = torch.zeros(V, 9, device=self.dev).index_add_(0, seen_by, w[:, None] * XXo)
                Hp[range(V), range(V)] += diag.view(V, 3, 3)
                gp.index_add_(0, seen_by, (w * to)[:, None] * Xo)

            Hp[range(V), range(V)] += torch.diag(self.w_prior)
            gp += self.w_prior * p0
            H = Hp.permute(0, 2, 1, 3).reshape(3 * V, 3 * V).cpu().double() + 1e-9 * torch.eye(3 * V, dtype=torch.float64)
            p = torch.linalg.solve(H, gp.reshape(-1).cpu().double()).float().view(V, 3).to(self.dev)  # tiny: CPU
        return p

    def apply(self, depth, p):
        return depth * torch.exp(p[:, 0, None, None] + p[:, 1, None, None] * self.gx + p[:, 2, None, None] * self.gy)
