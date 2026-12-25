"""VTK resources belonging exclusively to the main thread."""
from collections import defaultdict

import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

from weldstudio.collision.scene import _fixture_mesh, _platform, _positioner_pose, carrier_motion
from weldstudio.collision.torch import envelopes
from weldstudio.core.models import PE_COLLISION
from weldstudio.robot.kinematics import link_transforms
from weldstudio.robot.platforms import ENV_IDS
from weldstudio.trajectory.program import cell_mounts, home_axes
from .timeline import COLORS
from .viewport import RED, GOLD, DISABLED, poly, line


class RobotView:
    def __init__(self, viewport, project, kin, geometry):
        self.v, self.project, self.kin = viewport, project, kin
        self.actors, self.palette, self.paths = {}, {}, []
        self.materials = set()
        self.home = {}
        self.mounts = cell_mounts(project)
        self.base = np.reshape(kin.model.base_matrix, (4, 4))
        self.carrier = carrier_motion(project, kin.model)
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
        for i, key in enumerate(kin.links):
            color = ("#294963", "#197b92", "#7699b9", "#8ca9c2", "#236980", "#9db9cd",
                     "#2a617e", "#364e65")[i % 8]
            for mesh in kin.collision_meshes[key]:
                self.add("link:"+key, mesh, color, .87)
        torch_colors = {"喷嘴": "#e67e22", "鹅颈": "#b8cbe0", "枪体": "#1e6091"}
        for name, mesh in envelopes(project.cell).items():
            self.add("torch:"+name, mesh, torch_colors.get(name, "#1e6091"))
        for p in project.parts:
            self.add("part:"+p.id, geometry[p.id].mesh, "#9daec2", edges=True)
            self.home[p.id] = np.reshape(p.matrix, (4, 4))
        for f in project.fixtures:
            color = "#56687a" if f.id in ENV_IDS else "#9b6c3a"
            self.add("fixture:"+f.id, _fixture_mesh(f, project.assets), color, edges=True)
            self.home[f.id] = np.reshape(f.placement, (4, 4))
        for p in project.positioners:
            self.add("positioner:"+p.id, _platform(p.kind, p.carries_robot is not None),
                     "#da8733" if p.carries_robot else "#275276", edges=bool(p.carries_robot))
        self.wire = v.add_mesh(line([[0, 0, 0], [0, 0, project.cell.stickout_clearance_mm]]),
                               color=GOLD, line_width=3.2, pickable=False, render=False)
        self.marker = v._annotation(pv.Sphere(radius=7.), GOLD)
        self.marker.SetVisibility(False)
        self.tcp_actors = []
        self._last_tcp = None
        for direction, color in (((1, 0, 0), "#ed3446"), ((0, 1, 0), "#00975e"), ((0, 0, 1), "#1673ff")):
            arrow = pv.Arrow(start=(0, 0, 0), direction=direction, tip_length=.25,
                             tip_radius=.075, shaft_radius=.022, scale=85.)
            self.tcp_actors.append(v._annotation(arrow, color, layer=v.overlay))
        self.tcp_label = vtkBillboardTextActor3D()
        self.tcp_label.SetInput(" TCP ")
        self.tcp_label.SetDisplayOffset(0, 22)
        prop = self.tcp_label.GetTextProperty()
        prop.SetFontFamilyToArial()
        prop.SetFontSize(14)
        prop.BoldOn()
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        prop.SetColor(*pv.Color("#c05800").float_rgb)
        prop.SetBackgroundColor(1., .97, .91)
        prop.SetBackgroundOpacity(.9)
        self.tcp_label.PickableOff()
        self.tcp_label.UseBoundsOff()
        v.overlay.AddActor(self.tcp_label)
        self.welds = []
        self.active_weld_id = None
        v.weld_actors.clear()
        v.weld_pick_points.clear()
        for w in project.welds:
            coords = np.asarray([p.xyz for p in w.points], float)
            path = line(coords).tube(radius=2.4 if w.enabled else 1.5)
            actor = v.add_mesh(path, color="#027ee5" if w.enabled else DISABLED,
                               opacity=1. if w.enabled else .78, lighting=False, render=False, pickable=False)
            v.weld_actors[w.id] = actor
            v.weld_pick_points[w.id] = coords
            self.welds.append((w, actor))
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
        groups = defaultdict(list)
        for a, b in zip(solved.frames, solved.frames[1:]):
            if a.joints_deg is None or b.joints_deg is None:
                continue
            start, end = a.tcp_matrix[:3, 3], b.tcp_matrix[:3, 3]
            if np.linalg.norm(end-start) > .001:
                hit = "COLLISION" in (a.status, b.status)
                groups[b.segment_index, hit].extend((start, end))
        for (idx, hit), pts in groups.items():
            mesh = pv.line_segments_from_points(np.array(pts)).tube(radius=3 if hit else 2, n_sides=10)
            color = RED if hit else COLORS[solved.program.segments[idx].phase]
            self.paths.append((idx, self.v._annotation(mesh, color), color))

    def update_home(self, axes):
        program = next((p for p in self.project.programs if p.robot_id == self.kin.model.id), None)
        q = program.home_joints if program else (self.kin.model.joint_zeros or (0.,)*self.kin.dof)
        base = self.carrier.delta(axes) @ self.base if self.carrier else self.base
        links = {k: base @ m for k, m in link_transforms(self.kin, q).items()}
        tcp = links["tool_flange"] @ np.reshape(self.project.cell.tcp_matrix, (4, 4))
        self.update(links, tcp, axes, (), None)

    def pose(self, frame):
        self.update(frame.link_matrices, frame.tcp_matrix, frame.positioner_joints,
                    frame.diagnostics, frame.segment_index)

    def update_tcp_frame(self):
        show = self.v.show_torch and self.v.show_frames and self._last_tcp is not None
        for actor in self.tcp_actors:
            actor.SetVisibility(show)
        self.tcp_label.SetVisibility(show)

    def set_active_weld(self, weld_id):
        self.active_weld_id = weld_id

    def update(self, links, tcp, axes, diagnostics, segment):
        v = self.v
        v.update_guides()
        hit = {key for d in diagnostics if d.code == PE_COLLISION for key in d.detail["pair"]}
        visible_parts = {p.id for p in self.project.parts if p.visible}
        platforms = {p.id: _positioner_pose(p, self.parents[p.parent], axes[p.id])
                     for p in self.project.positioners}
        deltas = {k: m @ np.linalg.inv(self.zero[k]) for k, m in platforms.items()}
        if self.carrier:
            v.move_carrier_guides(deltas[self.carrier.pos.id])
        for key, actors in self.actors.items():
            kind, uid = key.split(":", 1)
            if kind == "link":
                visible, pose = v.show_robot and bool(links), links.get(uid)
            elif kind == "torch":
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
        self.wire.visibility = v.show_torch and bool(links)
        self.wire.user_matrix = tcp
        self._last_tcp = tcp if links else None
        if links:
            mat = vtkMatrix4x4()
            for r in range(4):
                for c in range(4):
                    mat.SetElement(r, c, float(tcp[r, c]))
            for actor in self.tcp_actors:
                actor.SetUserMatrix(mat)
            self.tcp_label.SetPosition(*tcp[:3, 3])
        self.update_tcp_frame()
        for weld, actor in self.welds:
            actor.user_matrix = deltas.get(self.mounts.get(weld.part_id), np.eye(4))
            selected = weld.id == self.active_weld_id
            actor.visibility = v.show_paths and (selected or not self.paths or not weld.enabled)
            if selected:
                color = GOLD if weld.enabled else "#c99a4a"
                opacity = 1. if weld.enabled else .9
            else:
                color = "#027ee5" if weld.enabled else DISABLED
                opacity = 1. if weld.enabled else .78
            actor.prop.color = color
            actor.prop.opacity = opacity
        for idx, actor, color in self.paths:
            actor.SetVisibility(v.show_paths)
            active = idx == segment
            rgb = GOLD if active and color != RED else color
            actor.GetProperty().SetColor(*pv.Color(rgb).float_rgb)
            actor.GetProperty().SetOpacity(1. if active or color == RED else .65)
        self.marker.SetVisibility(v.show_torch and bool(links))
        self.marker.SetPosition(*tcp[:3, 3])
        self.marker.GetProperty().SetColor(*pv.Color(RED if hit else GOLD).float_rgb)
        v.renderer.ResetCameraClippingRange()
        v.render()
