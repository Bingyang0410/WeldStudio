"""VTK resources belonging exclusively to the main thread."""
from bisect import bisect_left
from collections import defaultdict

import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

from weldstudio.collision.scene import (arm_key, _fixture_mesh, _positioner_pose, carrier_motion,
                                        positioner_meshes_for, has_tilt_link, tilt_pose)
from weldstudio.collision.torch import envelopes
from weldstudio.core.models import DUAL_PE_CODES, PE_COLLISION
from weldstudio.trajectory.dual_plan import DualSolvedTrajectory
from weldstudio.robot.kinematics import link_transforms
from weldstudio.robot.platforms import ENV_IDS, DUAL_PEDESTALS
from weldstudio.trajectory.program import cell_mounts, home_axes
from .timeline import COLORS
from .style import assignment_badge
from .viewport import RED, GOLD, DISABLED, poly, line


class RobotView:
    def __init__(self, viewport, project, kin, geometry):
        self.kins = list(kin) if isinstance(kin, (list, tuple)) else [kin]
        self.v, self.project, self.kin = viewport, project, self.kins[0]
        self.dual = len(self.kins) > 1
        self.arm_bodies = {}
        self.tools = {}
        self.carriers = {k.model.id: carrier_motion(project, k.model) for k in self.kins}
        self.actors, self.palette, self.paths = {}, {}, []
        self.materials = set()
        self.home = {}
        self.mounts = cell_mounts(project)
        self.base = np.reshape(self.kin.model.base_matrix, (4, 4))
        self.carrier = self.carriers[self.kin.model.id]
        self.parents = {r.id: np.reshape(r.base_matrix, (4, 4)) for r in project.robots}
        self.parents[None] = np.eye(4)
        self.axes_home = home_axes(project)
        self.zero = {p.id: _positioner_pose(p, self.parents[p.parent], self.axes_home[p.id])
                     for p in project.positioners}
        v = self.v
        v.renderer.clear_actors()
        v.overlay.RemoveAllViewProps()
        v.parts.clear()
        v.tools.clear()
        v.robot_mode = True
        for slot, chain in enumerate(self.kins, 1):
            self._add_arm(slot, chain)
        for p in project.parts:
            self.add("part:"+p.id, geometry[p.id].mesh, "#9daec2", edges=True)
            self.home[p.id] = np.reshape(p.matrix, (4, 4))
        for f in project.fixtures:
            color = "#56687a" if f.id in ENV_IDS else "#9b6c3a"
            if f.id in DUAL_PEDESTALS:
                color = ("#416e98", "#19887e")[DUAL_PEDESTALS.index(f.id)]
            self.add("fixture:"+f.id, _fixture_mesh(f, project.assets), color, edges=True)
            self.home[f.id] = np.reshape(f.placement, (4, 4))
        for p in project.positioners:
            color = "#da8733" if p.carries_robot else "#275276"
            if self.dual and p.carries_robot == self.kins[1].model.id:
                color = "#159b8a"
            for key, mesh in positioner_meshes_for(p).items():
                self.add("positioner:"+key, mesh, color if key == p.id else "#448b99",
                         edges=bool(p.carries_robot))
        self.tcp_labels = {uid: tool["label"] for uid, tool in self.tools.items()}
        primary = self.tools[self.kin.model.id]
        self.tcp_label, self.tcp_actors = primary["label"], primary["actors"]
        self.marker, self.wire = primary["marker"], primary["wire"]
        self._last_tcp = None
        self.home_hits = ()
        self.tcps = {}
        self.dual_assignment = None
        self.welds = []
        self.active_weld_id = None
        self.replace_welds(project)
        self.update_home(self.axes_home)
        bounds = np.array([actor.bounds for group in self.actors.values() for actor in group]).reshape(-1, 3, 2)
        lo, hi = bounds[:, :, 0].min(0), bounds[:, :, 1].max(0)
        v.focus = (lo+hi)/2
        v.span = max(hi-lo)*1.07
        v.fixture_actors = {f.id: self.actors["fixture:"+f.id][0] for f in project.fixtures}
        v.fit_points = self.world_points() if any(f.id in ENV_IDS for f in project.fixtures) else None
        v.workshop_floor(lo[2] if v.fit_points is None else v.fit_points[:, 2].min())
        v.draw_guides(project, kin)
        v.orient()

    def replace_welds(self, project):
        """Refresh a detached preview without reloading the robot and fixture meshes."""
        v = self.v
        for _, actor in self.welds:
            v.remove_actor(actor, reset_camera=False, render=False)
        for _, actor in v.weave_actors:
            v.overlay.RemoveActor(actor)
        self.welds.clear()
        v.weave_actors.clear()
        v.weld_actors.clear()
        v.weld_pick_points.clear()
        self.project = project
        self.mounts = cell_mounts(project)
        for part in project.parts:
            self.home[part.id] = np.reshape(part.matrix, (4, 4))
        radius = 2.4 if not self.dual else max(3., min(12., .004*max(k.reach_mm for k in self.kins)))
        for w in project.welds:
            coords = np.asarray([p.xyz for p in w.points], float)
            from weldstudio.trajectory.program import process_for
            weaving = any(spec.weave_width_mm and spec.weave is not False
                          for spec in process_for(project, w).passes)
            path = line(coords).tube(radius=(.28 if weaving else radius) if w.enabled else 1.5)
            actor = v.add_mesh(path, color="#027ee5" if w.enabled else DISABLED,
                               opacity=1. if w.enabled else .78, lighting=False, render=False, pickable=False)
            v.weld_actors[w.id] = actor
            v.weld_pick_points[w.id] = coords
            self.welds.append((w, actor))
            v.draw_weave(project, w, robot=True)

    def _add_arm(self, slot, kin):
        v, project = self.v, self.project
        uid = kin.model.id
        blue = ("#294963", "#197b92", "#7699b9", "#8ca9c2", "#236980", "#9db9cd", "#2a617e", "#364e65")
        green = ("#185349", "#128474", "#62ad99", "#61bfb3", "#188778", "#85c3b7", "#176457", "#225c54")

        def body(key, mesh, color, opacity=1.):
            name = arm_key(slot, key) if self.dual else key
            self.arm_bodies[name] = (uid, key.split(":", 1)[1])
            self.add(name, mesh, color, opacity)

        for i, key in enumerate(kin.links):
            for mesh in kin.collision_meshes[key]:
                body("link:"+key, mesh, (green if slot == 2 else blue)[i % 8], .87)
        colors = {"喷嘴": "#edac19" if slot == 2 else "#e67e22", "鹅颈": "#b8cbe0",
                  "枪体": "#097265" if slot == 2 else "#1e6091"}
        for name, mesh in envelopes(project.cell).items():
            body("torch:"+name, mesh, colors[name])
        wire = v.add_mesh(line([[0, 0, 0], [0, 0, project.cell.stickout_clearance_mm]]),
                          color=GOLD, line_width=3.2, pickable=False, render=False)
        marker = v._annotation(pv.Sphere(radius=7.), GOLD)
        marker.SetVisibility(False)
        actors = []
        for direction, color in (((1, 0, 0), "#ed3446"), ((0, 1, 0), "#00975e"), ((0, 0, 1), "#1673ff")):
            arrow = pv.Arrow(start=(0, 0, 0), direction=direction, tip_length=.25,
                             tip_radius=.075, shaft_radius=.022, scale=85.)
            actors.append(v._annotation(arrow, color, layer=v.overlay))
        label = vtkBillboardTextActor3D()
        label.SetInput(f" TCP-{slot} " if self.dual else " TCP ")
        offset = (-17 if slot == 1 else 17, 38) if self.dual else (0, 22)
        label.SetDisplayOffset(*offset)
        prop = label.GetTextProperty()
        prop.SetFontFamilyToArial()
        prop.SetFontSize(15 if self.dual else 14)
        prop.BoldOn()
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        prop.SetColor(*pv.Color("#006955" if slot == 2 else "#c05800").float_rgb)
        prop.SetBackgroundColor(1., .98, .94)
        prop.SetBackgroundOpacity(.94)
        label.PickableOff()
        label.UseBoundsOff()
        v.overlay.AddActor(label)
        self.tools[uid] = dict(wire=wire, marker=marker, label=label, actors=actors)

    def world_points(self):
        points = []
        for group in self.actors.values():
            for actor in group:
                m = actor.user_matrix
                points.append(actor.mapper.dataset.points @ m[:3, :3].T + m[:3, 3])
        return np.vstack(points)

    def add(self, key, mesh, color, opacity=1., edges=False):
        data = poly(mesh)
        if key.startswith("link:") and mesh.visual.kind == "face":
            data.cell_data["material"] = mesh.visual.face_colors[:, :3]
            style = dict(scalars="material", rgb=True, preference="cell", opacity=1.,
                         ambient=.37, diffuse=.68, specular=.15)
        else:
            style = dict(color=color, opacity=opacity, smooth_shading=True,
                         split_sharp_edges=True, ambient=.32, specular=.44, diffuse=.69)
        actor = self.v.add_mesh(data, **style,
                                specular_power=26, pickable=False, render=False, reset_camera=False)
        if "material" in data.cell_data:
            self.materials.add(id(actor))
        self.actors.setdefault(key, []).append(actor)
        self.palette[key] = color
        if edges:
            wire = self.v.add_mesh(poly(mesh).extract_feature_edges(feature_angle=38), color="#2c3b4a",
                                   line_width=1.4, render=False, pickable=False)
            self.actors[key].append(wire)

    def set_path(self, solved):
        for _, actor, _ in self.paths:
            self.v.overlay.RemoveActor(actor)
        self.paths.clear()
        self.marker.SetVisibility(False)
        if not solved:
            return
        if isinstance(solved, DualSolvedTrajectory):
            times = [c.t_s for c in solved.conflicts]
            for i, (rid, arm) in enumerate(solved.arm_trajectories.items()):
                self._add_paths(arm, rid, ("#1466ea", "#009e79")[i], times)
        else:
            self._add_paths(solved)

    def _add_paths(self, solved, rid=None, tint=None, times=()):
        groups = defaultdict(list)
        for a, b in zip(solved.frames, solved.frames[1:]):
            if a.joints_deg is None or b.joints_deg is None:
                continue
            start, end = a.tcp_matrix[:3, 3], b.tcp_matrix[:3, 3]
            if np.linalg.norm(end-start) > .001:
                i = bisect_left(times, a.t_s)
                hit = "COLLISION" in (a.status, b.status) or (i < len(times) and times[i] <= b.t_s)
                groups[b.segment_index, hit].extend((start, end))
        for (idx, hit), pts in groups.items():
            radius = max(3., solved.kin.reach_mm*.003) if rid else 2.
            if solved.weave_strategy == "sampled" and solved.program.segments[idx].phase == "weld":
                radius = .24
            mesh = pv.line_segments_from_points(np.array(pts)).tube(radius=radius*(1.5 if hit else 1), n_sides=10)
            color = RED if hit else tint or COLORS[solved.program.segments[idx].phase]
            self.paths.append(((rid, idx) if rid else idx, self.v._annotation(mesh, color), color))

    def update_home(self, axes):
        poses = {}
        for k in self.kins:
            uid = k.model.id
            program = next((p for p in self.project.programs if p.robot_id == uid), None)
            q = program.home_joints if program else (k.model.joint_zeros or (0.,)*k.dof)
            base = np.reshape(k.model.base_matrix, (4, 4))
            if self.carriers[uid]:
                base = self.carriers[uid].delta(axes) @ base
            links = {key: base @ m for key, m in link_transforms(k, q).items()}
            poses[uid] = (links, links["tool_flange"] @ np.reshape(self.project.cell.tcp_matrix, (4, 4)))
        self.update_multi(poses, axes, self.home_hits)

    def pose(self, frame):
        self.update(frame.link_matrices, frame.tcp_matrix, frame.positioner_joints,
                    frame.diagnostics, frame.segment_index)

    def pose_dual(self, frame):
        poses = {rid: (f.link_matrices, f.tcp_matrix) for rid, f in frame.arm_frames.items()}
        active = {(rid, f.segment_index) for rid, f in frame.arm_frames.items()}
        self.update_multi(poses, frame.positioner_joints, frame.diagnostics, segment=active)

    def update_tcp_frame(self):
        for uid, tool in self.tools.items():
            show = self.v.show_torch and self.v.show_frames and uid in self.tcps
            for actor in tool["actors"]:
                actor.SetVisibility(show)
            tool["label"].SetVisibility(show)

    def set_active_weld(self, weld_id):
        self.active_weld_id = weld_id

    def update(self, links, tcp, axes, diagnostics, segment):
        self.update_multi({self.kin.model.id: (links, tcp)}, axes, diagnostics, segment=segment)

    def update_multi(self, robot_poses, axes, diagnostics, *, segment=None):
        """robot id -> (world link transforms, world TCP) for a single shared snapshot."""
        v = self.v
        v.update_guides()
        hit = set()
        for event in diagnostics:
            if hasattr(event, "pair"):
                hit.update(event.pair)
            elif event.code == PE_COLLISION or event.code in DUAL_PE_CODES:
                hit.update(event.detail["pair"])
        visible_parts = {p.id for p in self.project.parts if p.visible}
        platforms = {p.id: _positioner_pose(p, self.parents[p.parent], axes.get(p.id, self.axes_home[p.id]))
                     for p in self.project.positioners}
        deltas = {k: m @ np.linalg.inv(self.zero[k]) for k, m in platforms.items()}
        for p in self.project.positioners:
            if has_tilt_link(p):
                platforms[p.id+":tilt"] = tilt_pose(platforms[p.id], axes.get(p.id, self.axes_home[p.id]))
        for carrier in self.carriers.values():
            if carrier:
                v.move_carrier_guides(deltas[carrier.pos.id], carrier.pos.id)
        for key, actors in self.actors.items():
            kind, uid = key.split(":", 1)
            if kind in ("link", "torch"):
                robot, name = self.arm_bodies[key]
                links, tcp = robot_poses.get(robot, ({}, None))
                if kind == "link":
                    visible, pose = v.show_robot and bool(links), links.get(name)
                else:
                    visible, pose = v.show_torch and bool(links), tcp
            elif kind == "positioner":
                visible, pose = True, platforms[uid]
            else:
                visible, pose = kind != "part" or uid in visible_parts, self.home[uid]
                if uid in self.mounts:
                    pose = deltas[self.mounts[uid]] @ pose
            for actor in actors:
                actor.visibility = visible
                if pose is not None:
                    actor.user_matrix = pose
                if kind in ("link", "torch") or actor is actors[0]:
                    # Direct cell RGB would obscure the red diagnostic color.
                    material = id(actor) in self.materials
                    if material:
                        actor.mapper.scalar_visibility = key not in hit
                    contact_color = "#dcaa8b" if kind == "part" else RED
                    actor.prop.color = contact_color if key in hit else self.palette[key]
                    actor.prop.opacity = .87 if kind == "link" and not material and key not in hit else 1.
        self.tcps = {}
        for uid, tool in self.tools.items():
            links, tcp = robot_poses.get(uid, ({}, None))
            tool["wire"].visibility = v.show_torch and bool(links)
            tool["marker"].SetVisibility(v.show_torch and bool(links))
            if not links:
                continue
            self.tcps[uid] = tcp
            tool["wire"].user_matrix = tcp
            mat = vtkMatrix4x4()
            mat.DeepCopy(tuple(tcp.ravel()))
            for actor in tool["actors"]:
                actor.SetUserMatrix(mat)
            tool["label"].SetPosition(*tcp[:3, 3])
            tool["marker"].SetPosition(*tcp[:3, 3])
            collision = any(self.arm_bodies.get(key, (None,))[0] == uid for key in hit)
            tool["marker"].GetProperty().SetColor(*pv.Color(RED if collision else GOLD).float_rgb)
        self._last_tcp = self.tcps.get(self.kin.model.id)
        self.update_tcp_frame()
        for weld, actor in v.weave_actors:
            actor.user_matrix = deltas.get(self.mounts.get(weld.part_id), np.eye(4))
            actor.visibility = v.show_paths
        for weld, actor in self.welds:
            table = self.mounts.get(weld.part_id)
            actor.user_matrix = deltas.get(table, np.eye(4))
            if table:
                coords = np.asarray([p.xyz for p in weld.points])
                v.weld_pick_points[weld.id] = coords @ deltas[table][:3, :3].T + deltas[table][:3, 3]
            selected = weld.id == self.active_weld_id and (weld.enabled or not self.project.active_setup_id)
            actor.visibility = v.show_paths and (selected or not self.paths or not weld.enabled or bool(table))
            if self.dual_assignment:
                color = GOLD if selected and weld.enabled else assignment_badge(self.dual_assignment, weld)[1]
                opacity = 1. if weld.enabled else .78
            elif selected:
                color = GOLD if weld.enabled else "#c99a4a"
                opacity = 1. if weld.enabled else .9
            else:
                color = "#027ee5" if weld.enabled else DISABLED
                opacity = 1. if weld.enabled else .78
            actor.prop.color = color
            actor.prop.opacity = opacity
        for idx, actor, color in self.paths:
            actor.SetVisibility(v.show_paths)
            active = idx in segment if isinstance(segment, set) else idx == segment
            rgb = GOLD if active and not self.dual and color != RED else color
            actor.GetProperty().SetColor(*pv.Color(rgb).float_rgb)
            actor.GetProperty().SetOpacity(1. if active or color == RED else (.83 if self.dual else .65))
        v.renderer.ResetCameraClippingRange()
        v.render()
