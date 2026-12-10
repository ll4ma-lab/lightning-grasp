# Copyright (c) Zhao-Heng Yin
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Interactive Lightning Grasp viewer (viser).

    uv run python viser_demo.py            # then open http://localhost:8080

Pick a hand and object, press "Generate grasps", and browse the solutions ranked by
grasp-quality metrics. Everything printed to the terminal (stage prints, tqdm bars)
is mirrored into the "Console" panel.
"""

import argparse
import random
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import trimesh
import viser
import viser.transforms as vtf

from lygra.robot import RobotFactory
from lygra.mesh import RobotMesh
from lygra.kinematics import batch_fk
from lygra.pipeline.runner import prepare_robot, prepare_object, run_grasp_synthesis
from lygra.grasp_metrics import (
    METRIC_SPECS, extract_contacts, compute_metrics, grasp_contacts, friction_cone_edges, rank,
)


REPO_ROOT = Path(__file__).resolve().parent
CONTACT_COLORS = [
    (230, 57, 70), (42, 157, 143), (69, 123, 157), (244, 162, 97),
    (131, 56, 236), (255, 190, 11), (58, 134, 255), (251, 86, 7),
]
PALM_COLOR = (40, 40, 40)
MAX_DROPDOWN = 200


# ---------------------------------------------------------------------------
# Console mirroring
# ---------------------------------------------------------------------------
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


class ConsoleBuffer:
    """Ring buffer of terminal lines. '\\r' rewinds the current line so tqdm bars update in place."""

    def __init__(self, max_lines=60):
        self.lines = deque(maxlen=max_lines)
        self.current = ""
        self.pending_cr = False
        self.lock = threading.Lock()
        self.version = 0

    def feed(self, s):
        s = _ANSI.sub("", s)
        with self.lock:
            for part in re.split(r"(\r|\n)", s):
                if part == "\n":
                    self.lines.append(self.current)
                    self.current = ""
                    self.pending_cr = False
                elif part == "\r":
                    self.pending_cr = True
                elif part:
                    if self.pending_cr:
                        self.current = ""
                        self.pending_cr = False
                    self.current += part
            self.version += 1

    def text(self):
        with self.lock:
            lines = list(self.lines) + ([self.current] if self.current else [])
        return "\n".join(lines)


class Tee:
    """Write-through wrapper for sys.stdout / sys.stderr that also feeds a ConsoleBuffer."""

    def __init__(self, stream, buffer):
        self._stream = stream
        self._buffer = buffer

    def write(self, s):
        self._stream.write(s)
        self._buffer.feed(s)
        return len(s)

    def flush(self):
        self._stream.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def discover_objects():
    paths = sorted((REPO_ROOT / "assets" / "object").glob("**/textured.obj"))
    return {p.parent.name: str(p) for p in paths}


def to_trimesh(m):
    if isinstance(m, trimesh.Scene):
        m = m.to_geometry()
    return m


def pose_to_viser(T):
    T = np.asarray(T, dtype=np.float64)
    return vtf.SO3.from_matrix(T[:3, :3]).wxyz, T[:3, 3]


def fmt_metric(key, value):
    for k, _, _, f in METRIC_SPECS:
        if k == key:
            return f.format(int(value)) if "d}" in f else f.format(float(value))
    return str(value)


METRIC_GUIDE = """
**ε (Ferrari–Canny L1)**: radius of the largest wrench ball inside the grasp wrench space (GWS),
built from linearized friction cones (8 edges, friction μ) at each contact with unit normal force.
ε > 0 ⇔ force closure; larger = can resist larger worst-case disturbance wrench. Torques are
normalized by the object's characteristic length (max vertex distance from its centre of mass).

**Wrench residual (NNLS)**: Lightning Grasp's own frictionless score: the residual of balancing
one contact normal (+ its torque, ×10) with a non-negative combination of the others. This is what the
contact optimizer minimizes; solutions are kept only if residual < 0.15 (evaluated here with NNLS run to
convergence, so values are ≤ the optimizer's estimate). Lower = closer to frictionless equilibrium.

**GWS volume**: 6D volume of the grasp wrench space hull. Larger = more wrench directions covered.

**σ_min(G), σ_min/σ_max(G)**: singular values of the 6×3k grasp matrix. Small σ_min means some wrench
direction is weakly controllable; the isotropy ratio near 1 = uniform manipulability.

**Contact error [mm]**: max distance between the hand's achieved contact point (via FK) and the
optimized target contact on the object.

**COM offset [mm]**: distance from the contact centroid to the object's centre of mass. Smaller tends to
reduce gravity-induced torques.

**Joint-limit margin**: min over joints of normalized distance to the closest joint limit
(0 = at a limit, 0.5 = mid-range).

Contacts: the finger contacts are optimized by the pipeline. A palm contact is detected when an object
surface point lies within 4 mm of a static (palm) link; it is shown as a dark sphere and included in all metrics.
"""


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
class GraspViewer:
    def __init__(self, server, args, console):
        self.server = server
        self.args = args
        self.console = console

        self.robot_cache = {}
        self.object_cache = {}
        self.run_lock = threading.Lock()
        self.metric_lock = threading.Lock()
        self._syncing = False

        # Current state
        self.robot_ctx = None
        self.object_ctx = None
        self.result = None
        self.contacts = None
        self.metrics = None
        self.order = np.zeros(0, dtype=int)
        self._dropdown_labels = []
        self.hand_handles = {}
        self.hand_name = None
        self.object_path = None
        self.object_handles = []

        self.objects = discover_objects()
        if args.object_mesh_path and Path(args.object_mesh_path).exists():
            default = Path(args.object_mesh_path).resolve()
            self.objects.setdefault(default.parent.name, str(default))
        self._build_gui()
        self._start_console_pump()

    # ------------------------------------------------------------------ GUI
    def _build_gui(self):
        gui = self.server.gui
        a = self.args

        with gui.add_folder("Setup"):
            self.gui_hand = gui.add_dropdown("Hand", list(RobotFactory._registry.keys()), initial_value=a.robot)
            obj_names = list(self.objects.keys())
            default_obj = Path(a.object_mesh_path).resolve().parent.name
            self.gui_object = gui.add_dropdown(
                "Object", obj_names + ["<custom path>"],
                initial_value=default_obj if default_obj in obj_names else obj_names[0],
            )
            self.gui_custom = gui.add_text("Custom mesh", "", visible=False, hint="Path to a mesh in meters")
            with gui.add_folder("Pipeline parameters", expand_by_default=False):
                self.gui_bo = gui.add_number("batch_size_outer", a.batch_size_outer, min=1, step=1)
                self.gui_bi = gui.add_number("batch_size_inner", a.batch_size_inner, min=1, step=1)
                self.gui_nc = gui.add_number("n_contact", a.n_contact, min=1, max=8, step=1)
                self.gui_ns = gui.add_number("n_sample_point", a.n_sample_point, min=128, step=128)
                self.gui_ik = gui.add_number("ik_finetune_iter", a.ik_finetune_iter, min=0, step=1)
                self.gui_zo = gui.add_number("zo_lr_sigma", float(a.zo_lr_sigma), min=0.0, step=0.5)
                self.gui_seed = gui.add_number("seed (-1 = random)", a.seed, step=1)
            self.gui_generate = gui.add_button("Generate grasps", icon=viser.Icon.PLAYER_PLAY)
            self.gui_status = gui.add_markdown("_Idle._")

        with gui.add_folder("Grasp selection"):
            self.metric_labels = {label: key for key, label, _, _ in METRIC_SPECS}
            self.gui_sort = gui.add_dropdown("Sort by", list(self.metric_labels.keys()))
            self.gui_grasp = gui.add_dropdown("Grasp", ["(none)"], disabled=True)
            self.gui_rank = gui.add_slider("Rank", min=0, max=1, step=1, initial_value=0, disabled=True)
            self.gui_nav = gui.add_button_group("Navigate", ["◀ Prev", "Next ▶", "Random"])
            self.gui_mu = gui.add_slider("Friction μ", min=0.1, max=1.5, step=0.05, initial_value=a.mu)

        with gui.add_folder("Grasp quality"):
            self.gui_metrics = gui.add_markdown("_No grasp selected._")
            with gui.add_folder("Summary (all grasps)", expand_by_default=False):
                self.gui_summary = gui.add_markdown("")
            with gui.add_folder("Metric guide", expand_by_default=False):
                gui.add_markdown(METRIC_GUIDE)

        with gui.add_folder("Display", expand_by_default=False):
            self.gui_show_hand = gui.add_checkbox("Hand", True)
            self.gui_hand_opacity = gui.add_slider("Hand opacity", 0.1, 1.0, 0.05, 0.85)
            self.gui_show_object = gui.add_checkbox("Object", True)
            self.gui_show_points = gui.add_checkbox("Object samples", False)
            self.gui_show_contacts = gui.add_checkbox("Contacts", True)
            self.gui_show_normals = gui.add_checkbox("Contact normals", True)
            self.gui_show_cones = gui.add_checkbox("Friction cones", True)
            self.gui_show_achieved = gui.add_checkbox("Achieved hand contacts", False)

        # Console in a separate docked panel so it stays visible.
        panel = gui.add_panel()
        with panel.add_tab("Console", icon=viser.Icon.TERMINAL):
            self.gui_console = gui.add_markdown("```\n\n```")
        panel.dock_right()

        # Callbacks
        self.gui_object.on_update(lambda _: setattr(self.gui_custom, "visible", self.gui_object.value == "<custom path>"))
        self.gui_generate.on_click(lambda _: self._spawn(self._generate))
        self.gui_sort.on_update(lambda _: self._refresh_ranking())
        self.gui_grasp.on_update(self._on_grasp_dropdown)
        self.gui_rank.on_update(self._on_rank_slider)
        self.gui_nav.on_click(self._on_nav)
        self.gui_mu.on_update(lambda _: self._spawn(self._rescore))

        for cb in (self.gui_show_hand, self.gui_hand_opacity):
            cb.on_update(lambda _: self._apply_hand_style())
        for cb in (self.gui_show_object, self.gui_show_points, self.gui_show_contacts,
                   self.gui_show_normals, self.gui_show_cones, self.gui_show_achieved):
            cb.on_update(lambda _: self._show_current())

    def _start_console_pump(self):
        def pump():
            last = -1
            while True:
                v = self.console.version
                if v != last:
                    last = v
                    self.gui_console.content = "```\n" + self.console.text().replace("```", "'''") + "\n```"
                time.sleep(0.2)
        threading.Thread(target=pump, daemon=True).start()

    @staticmethod
    def _spawn(fn):
        threading.Thread(target=fn, daemon=True).start()

    # ------------------------------------------------------------ pipeline
    def _object_path(self):
        if self.gui_object.value == "<custom path>":
            return str(Path(self.gui_custom.value).expanduser().resolve())
        return self.objects[self.gui_object.value]

    def _generate(self):
        if not self.run_lock.acquire(blocking=False):
            return
        self.gui_generate.disabled = True
        t0 = time.time()
        try:
            hand = self.gui_hand.value
            obj_path = self._object_path()
            if not Path(obj_path).exists():
                print(f"[viser] Object mesh not found: {obj_path}")
                self.gui_status.content = f"**Error:** mesh not found `{obj_path}`"
                return

            seed = int(self.gui_seed.value)
            if seed >= 0:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)

            # Release previous results before allocating new GPU buffers.
            self.result = self.contacts = self.metrics = None
            torch.cuda.empty_cache()

            print(f"\n===== Generate: hand={hand}  object={Path(obj_path).parent.name} =====")
            self.gui_status.content = f"_Running ({hand} / {Path(obj_path).parent.name})…_"

            if hand not in self.robot_cache:
                self.gui_status.content = f"_Building contact field for {hand} (first time only)…_"
                self.robot_cache[hand] = prepare_robot(hand, cf_accel=self.args.cf_accel)
            else:
                print(f"[viser] Using cached contact field for '{hand}'")
            robot_ctx = self.robot_cache[hand]

            n_sample = int(self.gui_ns.value)
            key = (obj_path, n_sample, float(self.gui_zo.value))
            if key not in self.object_cache:
                self.object_cache[key] = prepare_object(obj_path, n_sample, float(self.gui_zo.value))
            object_ctx = self.object_cache[key]

            self.gui_status.content = "_Synthesizing grasps…_"
            result = run_grasp_synthesis(
                robot_ctx, object_ctx,
                batch_size_outer=int(self.gui_bo.value),
                batch_size_inner=int(self.gui_bi.value),
                n_contact=int(self.gui_nc.value),
                ik_finetune_iter=int(self.gui_ik.value),
                object_pose_sampling_strategy=self.args.object_pose_sampling_strategy,
            )
            t_synth = time.time() - t0

            self.robot_ctx, self.object_ctx = robot_ctx, object_ctx
            self._ensure_scene_assets()

            n = len(result["q"])
            if n == 0:
                self.result = None
                self.gui_status.content = f"**No grasps found** ({t_synth:.1f} s). Try larger batch sizes or another seed."
                self._set_grasp_options([])
                return

            self.gui_status.content = f"_Scoring {n} grasps…_"
            print("[viser] Extracting contacts (palm detection, FK contact error)")
            contacts = extract_contacts(result, robot_ctx, object_ctx)
            metrics = compute_metrics(contacts, mu=float(self.gui_mu.value))
            self.result, self.contacts, self.metrics = result, contacts, metrics

            dt = time.time() - t0
            print(f"[viser] Done: {n} grasps, synthesis {t_synth:.2f} s, total {dt:.2f} s")
            self.gui_status.content = f"**Done:** {n} grasps — synthesis {t_synth:.1f} s, total {dt:.1f} s"
            self._refresh_ranking()
        except Exception as e:  # keep the server alive; show the error in the GUI
            import traceback
            traceback.print_exc()
            self.gui_status.content = f"**Error:** `{type(e).__name__}: {e}`"
        finally:
            self.gui_generate.disabled = False
            self.run_lock.release()

    def _rescore(self):
        contacts = self.contacts
        if contacts is None or not self.metric_lock.acquire(blocking=False):
            return
        try:
            mu = float(self.gui_mu.value)
            metrics = compute_metrics(contacts, mu=mu)
            if contacts is self.contacts:      # a new generation may have replaced the results meanwhile
                self.metrics = metrics
                self._refresh_ranking(keep_selection=True)
        finally:
            self.metric_lock.release()
        # The slider may have moved while we were scoring; catch up with the latest value.
        if contacts is self.contacts and mu != float(self.gui_mu.value):
            self._rescore()

    # ------------------------------------------------------------- ranking
    def _current_index(self):
        if self.metrics is None or len(self.order) == 0:
            return None
        return int(self.order[int(self.gui_rank.value)])

    def _grasp_label(self, r, i):
        m = self.metrics
        fc = "FC✓" if m["force_closure"][i] else "FC✗"
        palm = " +palm" if self.contacts["palm_found"][i] else ""
        return f"#{r:<4d} id {i}  ε={m['epsilon'][i]:.3f}  res={m['wrench_residual'][i]:.3f}  {fc}{palm}"

    def _set_grasp_options(self, labels):
        self._syncing = True
        try:
            if labels:
                self.gui_grasp.options = labels
                self.gui_grasp.disabled = False
                self.gui_rank.max = max(len(self.order) - 1, 1)
                self.gui_rank.disabled = len(self.order) <= 1
            else:
                self.gui_grasp.options = ["(none)"]
                self.gui_grasp.disabled = True
                self.gui_rank.disabled = True
                self.gui_metrics.content = "_No grasp selected._"
                self.gui_summary.content = ""
                self._clear_contacts()
        finally:
            self._syncing = False

    def _refresh_ranking(self, keep_selection=False):
        if self.metrics is None:
            return
        prev = self._current_index() if keep_selection else None
        self.order = rank(self.metrics, self.metric_labels[self.gui_sort.value])
        self._dropdown_labels = [self._grasp_label(r, i) for r, i in enumerate(self.order[:MAX_DROPDOWN])]
        self._set_grasp_options(self._dropdown_labels)
        self._update_summary()
        r = int(np.where(self.order == prev)[0][0]) if prev is not None else 0
        self._select_rank(r)

    def _select_rank(self, r):
        n = len(self.order)
        if n == 0:
            return
        r = int(np.clip(r, 0, n - 1))
        self._syncing = True
        try:
            self.gui_rank.value = r
            if r < len(self._dropdown_labels):
                self.gui_grasp.value = self._dropdown_labels[r]
        finally:
            self._syncing = False
        self._show_current()

    def _on_grasp_dropdown(self, _):
        if self._syncing or self.metrics is None:
            return
        try:
            r = self._dropdown_labels.index(self.gui_grasp.value)
        except ValueError:
            return
        self._select_rank(r)

    def _on_rank_slider(self, _):
        if self._syncing or self.metrics is None:
            return
        self._select_rank(int(self.gui_rank.value))

    def _on_nav(self, _):
        if self.metrics is None:
            return
        r = int(self.gui_rank.value)
        v = self.gui_nav.value
        if v.startswith("◀"):
            r -= 1
        elif v.startswith("Next"):
            r += 1
        else:
            r = random.randint(0, len(self.order) - 1)
        self._select_rank(r)

    # -------------------------------------------------------------- scene
    def _ensure_scene_assets(self):
        """(Re)build hand link meshes and object mesh when the hand / object changed."""
        scene = self.server.scene
        robot = self.robot_ctx.robot
        if self.hand_name != self.robot_ctx.name:
            for h in self.hand_handles.values():
                h.remove()
            self.hand_handles = {}
            robot_mesh = RobotMesh(robot.urdf_path, mesh_scale=robot.get_mesh_scale())
            for link in self.robot_ctx.tree.links:
                try:
                    m = to_trimesh(robot_mesh.get_link_visual_mesh(link))
                except Exception as e:
                    print(f"[viser] Skipping visual mesh for {link}: {e}")
                    continue
                if m is None or len(m.faces) == 0:
                    continue
                self.hand_handles[link] = scene.add_mesh_simple(
                    f"/hand/{link}", np.asarray(m.vertices, dtype=np.float32), np.asarray(m.faces, dtype=np.uint32),
                    color=(200, 200, 210), opacity=float(self.gui_hand_opacity.value),
                )
            self.hand_name = self.robot_ctx.name
            self._apply_hand_style()

        if self.object_path != self.object_ctx.mesh_path:
            for h in self.object_handles:
                h.remove()
            self.object_frame = scene.add_frame("/object", show_axes=False)
            self.object_mesh_handle = scene.add_mesh_trimesh("/object/mesh", self.object_ctx.object.mesh)
            self.object_points_handle = scene.add_point_cloud(
                "/object/points", self.object_ctx.points_all.cpu().numpy(), colors=(30, 30, 30), point_size=0.0015,
            )
            self.object_handles = [self.object_points_handle, self.object_mesh_handle, self.object_frame]
            self.object_path = self.object_ctx.mesh_path

    def _apply_hand_style(self):
        for h in self.hand_handles.values():
            h.visible = bool(self.gui_show_hand.value)
            h.opacity = float(self.gui_hand_opacity.value)

    def _clear_contacts(self):
        for name in getattr(self, "_contact_names", []):
            try:
                self.server.scene.remove_by_name(name)
            except Exception:
                pass
        self._contact_names = []

    def _show_current(self):
        i = self._current_index()
        if i is None or self.result is None:
            return
        scene = self.server.scene
        q = self.result["q"][i:i + 1]

        # Hand
        with torch.no_grad():
            link_poses = batch_fk(self.robot_ctx.tree, q.float())["link"][0].cpu().numpy()
        for li, link in enumerate(self.robot_ctx.tree.links):
            h = self.hand_handles.get(link)
            if h is not None:
                h.wxyz, h.position = pose_to_viser(link_poses[li])
        self._apply_hand_style()

        # Object
        self.object_frame.wxyz, self.object_frame.position = pose_to_viser(self.result["object_pose"][i].cpu().numpy())
        self.object_mesh_handle.visible = bool(self.gui_show_object.value)
        self.object_points_handle.visible = bool(self.gui_show_points.value)

        # Contacts
        self._clear_contacts()
        pos, nrm, is_palm = grasp_contacts(self.contacts, i)
        mu = float(self.gui_mu.value)
        names = []
        if self.gui_show_contacts.value:
            for k, (p, palm) in enumerate(zip(pos, is_palm)):
                name = f"/contacts/c{k}"
                scene.add_icosphere(name, radius=0.004, color=PALM_COLOR if palm else CONTACT_COLORS[k % 8], position=p)
                names.append(name)
            scene.add_icosphere("/contacts/com", radius=0.003, color=(255, 255, 255), position=self.contacts["com"][i])
            names.append("/contacts/com")
        if self.gui_show_achieved.value:
            for k, p in enumerate(self.contacts["achieved_pos"][i]):
                name = f"/contacts/achieved{k}"
                scene.add_icosphere(name, radius=0.002, color=(255, 255, 255), opacity=0.9, position=p)
                names.append(name)
        if self.gui_show_normals.value and len(pos):
            # Arrow tail outside the object, head at the contact: the direction the contact pushes.
            seg = np.stack([pos - 0.03 * nrm, pos], axis=1)
            cols = np.array([PALM_COLOR if pa else CONTACT_COLORS[k % 8] for k, pa in enumerate(is_palm)], dtype=np.uint8)
            scene.add_line_segments("/contacts/normals", seg, np.repeat(cols[:, None], 2, axis=1), thickness=0.0012)
            names.append("/contacts/normals")
        if self.gui_show_cones.value and len(pos):
            edges = friction_cone_edges(nrm, mu)                                       # [k, E, 3]
            edges = edges / np.linalg.norm(edges, axis=-1, keepdims=True)
            tips = pos[:, None]
            tails = tips - 0.02 * edges
            seg = np.stack([tails, np.broadcast_to(tips, tails.shape)], axis=2).reshape(-1, 2, 3)
            cols = np.array([PALM_COLOR if pa else CONTACT_COLORS[k % 8] for k, pa in enumerate(is_palm)], dtype=np.uint8)
            cols = np.repeat(np.repeat(cols[:, None], edges.shape[1], axis=1).reshape(-1, 1, 3), 2, axis=1)
            scene.add_line_segments("/contacts/cones", seg, cols, thickness=0.0006)
            names.append("/contacts/cones")
        self._contact_names = names

        self._update_metrics_panel(i)

    # ------------------------------------------------------------ panels
    def _update_metrics_panel(self, i):
        m, c = self.metrics, self.contacts
        n = len(self.order)
        rows = ["| Metric | Value | Better than |", "|---|---|---|"]
        for key, label, hib, _ in METRIC_SPECS:
            vals = np.asarray(m[key], dtype=float)
            v = vals[i]
            pct = (vals < v).mean() if hib else (vals > v).mean()
            rows.append(f"| {label} | {fmt_metric(key, v)} | {100 * pct:.0f}% |")
        fc = "✅ force closure" if m["force_closure"][i] else "❌ not force closure"

        crow = ["| # | Link | Error [mm] |", "|---|---|---|"]
        err = np.linalg.norm(c["achieved_pos"][i] - c["finger_pos"][i], axis=-1) * 1000
        for k, link in enumerate(c["finger_link_names"][i]):
            crow.append(f"| {k} | {link} | {err[k]:.2f} |")
        if c["palm_found"][i]:
            crow.append(f"| palm | {', '.join(self.robot_ctx.robot.get_static_links())} | gap {c['palm_dist'][i] * 1000:.1f} |")

        q = self.result["q"][i].cpu().numpy()
        self.gui_metrics.content = (
            f"**Grasp id {i}** (rank {int(self.gui_rank.value)} / {n}, sorted by {self.gui_sort.value}): "
            f"{fc} at μ={float(self.gui_mu.value):.2f}\n\n"
            + "\n".join(rows) + "\n\n**Contacts**\n\n" + "\n".join(crow)
            + "\n\n**q** = `" + np.array2string(q, precision=3, separator=", ", max_line_width=1000) + "`"
        )

    def _update_summary(self):
        m, c = self.metrics, self.contacts
        n = len(m["epsilon"])
        eps = m["epsilon"]
        self.gui_summary.content = "\n".join([
            "| | |", "|---|---|",
            f"| Grasps | {n} |",
            f"| Force closure | {m['force_closure'].mean() * 100:.1f}% |",
            f"| With palm contact | {c['palm_found'].mean() * 100:.1f}% |",
            f"| ε median / max | {np.median(eps):.4f} / {eps.max():.4f} |",
            f"| Residual median | {np.median(m['wrench_residual']):.4f} |",
            f"| Contact error median | {np.median(m['contact_error_mm']):.2f} mm |",
        ])


def get_args():
    p = argparse.ArgumentParser(description="Lightning Grasp interactive viewer (viser)")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--robot", type=str, default="allegro")
    p.add_argument("--object_mesh_path", type=str, default="./assets/object/ycb/013_apple/textured.obj")
    p.add_argument("--batch_size_outer", type=int, default=128)
    p.add_argument("--batch_size_inner", type=int, default=128)
    p.add_argument("--n_contact", type=int, default=3)
    p.add_argument("--n_sample_point", type=int, default=2048)
    p.add_argument("--ik_finetune_iter", type=int, default=5)
    p.add_argument("--zo_lr_sigma", type=float, default=5)
    p.add_argument("--cf_accel", type=str, default="lbvhs2")
    p.add_argument("--object_pose_sampling_strategy", type=str, default="canonical")
    p.add_argument("--mu", type=float, default=0.5, help="Friction coefficient for quality metrics")
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--no_autorun", action="store_true", help="Do not generate grasps on startup")
    return p.parse_args()


def main():
    args = get_args()
    console = ConsoleBuffer()
    sys.stdout = Tee(sys.stdout, console)
    sys.stderr = Tee(sys.stderr, console)

    server = viser.ViserServer(host=args.host, port=args.port)
    viewer = GraspViewer(server, args, console)
    print(f"[viser] Lightning Grasp viewer running at http://localhost:{args.port}")
    if not args.no_autorun:
        viewer._spawn(viewer._generate)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
