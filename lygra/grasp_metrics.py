# Copyright (c) Zhao-Heng Yin
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Grasp quality metrics for Lightning Grasp solutions.

Two stages:

    contacts = extract_contacts(result, robot_ctx, object_ctx)   # geometry, independent of friction
    metrics  = compute_metrics(contacts, mu=0.5)                 # wrench-space metrics

All quantities are expressed in the hand (base) frame, the frame `result` lives in.
Contact normals are *inward* object normals, i.e. the direction a contact pushes on the object.
"""

import numpy as np
import torch
import trimesh
from scipy.spatial import ConvexHull
from tqdm import tqdm

from lygra.kinematics import batch_fk
from lygra.mesh import RobotMesh
from lygra.batch_grasp_optimizer import compute_wrench_score_vectorized


# key, label, higher_is_better, format
METRIC_SPECS = [
    ("epsilon",          "ε (Ferrari–Canny L1)",   True,  "{:.4f}"),
    ("wrench_residual",  "Wrench residual (NNLS)", False, "{:.4f}"),
    ("gws_volume",       "GWS volume",             True,  "{:.3e}"),
    ("G_sigma_min",      "σ_min(G)",               True,  "{:.4f}"),
    ("G_isotropy",       "σ_min/σ_max(G)",         True,  "{:.4f}"),
    ("contact_error_mm", "Contact error [mm]",     False, "{:.2f}"),
    ("com_offset_mm",    "COM offset [mm]",        False, "{:.1f}"),
    ("joint_margin",     "Joint-limit margin",     True,  "{:.3f}"),
    ("n_contacts",       "# contacts",             True,  "{:d}"),
]
METRIC_KEYS = [k for k, *_ in METRIC_SPECS]
HIGHER_IS_BETTER = {k: hib for k, _, hib, _ in METRIC_SPECS}


def _transform_points(T, p):
    """T: [B, 4, 4], p: [B, M, 3] -> [B, M, 3]"""
    return torch.einsum("bij,bmj->bmi", T[:, :3, :3], p) + T[:, None, :3, 3]


def _sample_static_link_points(robot, n_points=2000):
    """Sample points on static (palm) link collision meshes, in each link's frame."""
    robot_mesh = RobotMesh(robot.urdf_path, mesh_scale=robot.get_mesh_scale())
    out = {}
    for link in robot.get_static_links():
        mesh = robot_mesh.get_link_collision_mesh(link)
        if mesh is None or len(mesh.faces) == 0:
            continue
        pts, _ = trimesh.sample.sample_surface(mesh, n_points)
        out[link] = torch.from_numpy(np.asarray(pts)).float().cuda()
    return out


@torch.no_grad()
def extract_contacts(
    result,
    robot_ctx,
    object_ctx,
    palm_contact_threshold=0.004,
    chunk=8,
):
    """Collect per-grasp contact geometry and the friction-independent metrics.

    Finger contacts come from the optimized targets. Contacts against static links
    (palm) are not carried through the pipeline, so they are recovered geometrically:
    the object surface point closest to the palm is used if it is within
    `palm_contact_threshold` meters.
    """
    tree = robot_ctx.tree
    q = result["q"].float()
    N = q.shape[0]
    K = result["target_pos"].shape[1] if N > 0 else 0
    device = q.device

    obj_pose = result["object_pose"].float()                  # [N, 4, 4]
    R = obj_pose[:, :3, :3]
    mesh = object_ctx.object.mesh
    com_obj = torch.tensor(np.asarray(mesh.center_mass), device=device).float()
    r_char = float(np.linalg.norm(mesh.vertices - np.asarray(mesh.center_mass), axis=1).max())
    com = (R @ com_obj) + obj_pose[:, :3, 3]                  # [N, 3]

    pts_obj = object_ctx.points_all                           # [M, 3]
    nrm_obj = object_ctx.normals_all                          # [M, 3] outward

    # --- Finger contacts --------------------------------------------------
    finger_pos = result["target_pos"].float()                 # [N, K, 3]
    # Inward normal from the nearest object sample (robust to sign conventions upstream).
    p_in_obj = torch.einsum("bji,bkj->bki", R, finger_pos - obj_pose[:, None, :3, 3])
    finger_normal = torch.empty_like(finger_pos)
    for s in range(0, N, 256):
        d = torch.cdist(p_in_obj[s:s + 256], pts_obj[None].expand(min(256, N - s), -1, -1))
        nn_idx = d.argmin(dim=-1)                             # [b, K]
        n_out = nrm_obj[nn_idx]                               # [b, K, 3]
        finger_normal[s:s + 256] = -torch.einsum("bij,bkj->bki", R[s:s + 256], n_out)

    # Achieved contact points on the hand (FK of contact points in link frames).
    link_poses = batch_fk(tree, q)["link"]                    # [N, L, 4, 4]
    link_ids = result["contact_link_id"].long()               # [N, K]
    lp = link_poses[torch.arange(N, device=device)[:, None], link_ids]   # [N, K, 4, 4]
    achieved = (lp[..., :3, :3] @ result["contact_pos"].float().unsqueeze(-1)).squeeze(-1) + lp[..., :3, 3]
    contact_error = (achieved - finger_pos).norm(dim=-1)      # [N, K]

    # --- Palm (static link) contacts -------------------------------------
    palm_found = torch.zeros(N, dtype=torch.bool, device=device)
    palm_pos = torch.zeros(N, 3, device=device)
    palm_normal = torch.zeros(N, 3, device=device)
    palm_dist = torch.full((N,), float("inf"), device=device)

    static_pts = getattr(robot_ctx, "_static_link_points", None)
    if static_pts is None:
        static_pts = _sample_static_link_points(robot_ctx.robot)
        robot_ctx._static_link_points = static_pts

    for link, local_pts in static_pts.items():
        lid = tree.get_link_id(link)
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            b = e - s
            palm_h = _transform_points(link_poses[s:e, lid], local_pts[None].expand(b, -1, -1))   # [b, P, 3]
            obj_h = _transform_points(obj_pose[s:e], pts_obj[None].expand(b, -1, -1))             # [b, M, 3]
            d = torch.cdist(obj_h, palm_h).min(dim=-1).values                                     # [b, M]
            dmin, idx = d.min(dim=-1)                                                              # [b]
            better = dmin < palm_dist[s:e]
            palm_dist[s:e] = torch.where(better, dmin, palm_dist[s:e])
            ar = torch.arange(b, device=device)
            palm_pos[s:e][better] = obj_h[ar, idx][better]
            n_h = -(R[s:e] @ nrm_obj[idx].unsqueeze(-1)).squeeze(-1)
            palm_normal[s:e][better] = n_h[better]

    palm_found = palm_dist < palm_contact_threshold

    # --- Friction-independent metrics -------------------------------------
    all_pos = torch.cat([finger_pos, palm_pos[:, None]], dim=1)          # [N, K+1, 3]
    all_nrm = torch.cat([finger_normal, palm_normal[:, None]], dim=1)
    mask = torch.cat([torch.ones(N, K, device=device), palm_found[:, None].float()], dim=1)

    if N > 0:
        # Lightning Grasp's own frictionless wrench-balance residual (what the optimizer minimizes).
        # Run NNLS to convergence (the optimizer uses few warm-started iterations instead).
        residual, _ = compute_wrench_score_vectorized(
            all_pos, all_nrm, valid_mask=mask.contiguous(), nnls_num_iters=300
        )
    else:
        residual = torch.zeros(0, device=device)

    centroid = (all_pos * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    com_offset = (centroid - com).norm(dim=-1)

    lo, hi = tree.get_actuated_joint_limit()
    lo = torch.from_numpy(lo).to(device)
    hi = torch.from_numpy(hi).to(device)
    margin = torch.minimum(q - lo, hi - q) / (hi - lo).clamp(min=1e-6)
    joint_margin = margin.min(dim=-1).values if N > 0 else torch.zeros(0, device=device)

    def np_(x):
        return x.detach().cpu().numpy()

    return {
        "n": N,
        "n_finger": K,
        "r_char": r_char,
        "com": np_(com),
        "finger_pos": np_(finger_pos),
        "finger_normal": np_(finger_normal),
        "achieved_pos": np_(achieved),
        "finger_link_names": [[tree.links[i] for i in row] for row in np_(link_ids).tolist()],
        "palm_found": np_(palm_found),
        "palm_pos": np_(palm_pos),
        "palm_normal": np_(palm_normal),
        "palm_dist": np_(palm_dist),
        "wrench_residual": np_(residual),
        "contact_error_mm": np_(contact_error.max(dim=-1).values * 1000.0) if N > 0 else np.zeros(0),
        "com_offset_mm": np_(com_offset * 1000.0),
        "joint_margin": np_(joint_margin),
    }


def grasp_contacts(contacts, i):
    """Return (positions [k,3], inward normals [k,3], is_palm [k]) for grasp i."""
    pos = contacts["finger_pos"][i]
    nrm = contacts["finger_normal"][i]
    is_palm = np.zeros(len(pos), dtype=bool)
    if contacts["palm_found"][i]:
        pos = np.concatenate([pos, contacts["palm_pos"][i:i + 1]])
        nrm = np.concatenate([nrm, contacts["palm_normal"][i:i + 1]])
        is_palm = np.append(is_palm, True)
    return pos, nrm, is_palm


def friction_cone_edges(normals, mu, n_edges=8):
    """Linearized friction cones. normals: [k, 3] unit -> forces [k, n_edges, 3] with unit normal component."""
    n = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    helper = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    t1 = np.cross(n, helper)
    t1 /= np.linalg.norm(t1, axis=-1, keepdims=True)
    t2 = np.cross(n, t1)
    th = np.linspace(0, 2 * np.pi, n_edges, endpoint=False)
    return n[:, None] + mu * (np.cos(th)[None, :, None] * t1[:, None] + np.sin(th)[None, :, None] * t2[:, None])


def grasp_matrix(pos, com, r_char):
    """6 x 3k grasp matrix with torques normalized by the object's characteristic length."""
    blocks = []
    for p in pos:
        x, y, z = (p - com) / r_char
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        blocks.append(np.vstack([np.eye(3), skew]))
    return np.hstack(blocks)


def ferrari_canny(pos, normals, com, r_char, mu, n_edges=8):
    """Returns (epsilon, gws_volume). epsilon > 0 iff the grasp is in force closure."""
    forces = friction_cone_edges(normals, mu, n_edges)                     # [k, E, 3]
    torques = np.cross((pos - com)[:, None] / r_char, forces)              # [k, E, 3]
    W = np.concatenate([forces, torques], axis=-1).reshape(-1, 6)
    try:
        hull = ConvexHull(W)
    except Exception:
        return 0.0, 0.0
    # Facet equations: normal . x + offset <= 0 for interior points (normals are unit).
    offsets = hull.equations[:, -1]
    eps = float(-offsets.max()) if (offsets < 0).all() else 0.0
    return eps, float(hull.volume)


def compute_metrics(contacts, mu=0.5, n_edges=8, progress=True):
    """Friction-dependent metrics merged with the ones from extract_contacts. Returns {key: np.ndarray[N]}."""
    N = contacts["n"]
    eps = np.zeros(N)
    vol = np.zeros(N)
    smin = np.zeros(N)
    iso = np.zeros(N)
    ncon = np.zeros(N, dtype=int)

    it = range(N)
    if progress:
        it = tqdm(it, desc=f"Scoring grasps (mu={mu:.2f})")
    for i in it:
        pos, nrm, _ = grasp_contacts(contacts, i)
        com = contacts["com"][i]
        ncon[i] = len(pos)
        eps[i], vol[i] = ferrari_canny(pos, nrm, com, contacts["r_char"], mu, n_edges)
        s = np.linalg.svd(grasp_matrix(pos, com, contacts["r_char"]), compute_uv=False)
        smin[i] = s[-1] if len(s) >= 6 else 0.0
        iso[i] = smin[i] / max(s[0], 1e-12)

    return {
        "epsilon": eps,
        "force_closure": eps > 0,
        "gws_volume": vol,
        "G_sigma_min": smin,
        "G_isotropy": iso,
        "n_contacts": ncon,
        "wrench_residual": contacts["wrench_residual"],
        "contact_error_mm": contacts["contact_error_mm"],
        "com_offset_mm": contacts["com_offset_mm"],
        "joint_margin": contacts["joint_margin"],
    }


def rank(metrics, key):
    """Indices sorted best-first by metric `key`."""
    v = np.asarray(metrics[key], dtype=float)
    return np.argsort(-v if HIGHER_IS_BETTER[key] else v, kind="stable")
