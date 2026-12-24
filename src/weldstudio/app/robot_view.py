"""VTK resources belonging exclusively to the main thread."""
from collections import defaultdict

import numpy as np
import pyvista as pv

from weldstudio.collision.scene import _fixture_mesh, _platform, _positioner_pose
from weldstudio.collision.torch import envelopes
from weldstudio.core.models import PE_COLLISION
from weldstudio.robot.kinematics import link_transforms
from weldstudio.robot.platforms import ENV_IDS
from weldstudio.trajectory.program import cell_mounts, home_axes
from .timeline import COLORS
from .viewport import RED, GOLD, poly, line


class RobotView:
    def __init__(self, viewport, project, kin, geometry):
        self.v, self.project, self.kin = viewport, project, kin
        self.actors, self.palette, self.paths = {}, {}, []
        self.materials = set()
        self.home = {}
        self.mounts = cell_mounts(project)
        self.base = np.reshape(kin.model.base_matrix, (4, 4))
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
        for name, mesh in envelopes(project.cell).items():
            self.add("torch:"+name, mesh, "#d88522" if name == "喷嘴" else "#265374")
        for p in project.parts:
            self.add("part:"+p.id, geometry[p.id].mesh, "#9daec2", edges=True)
            self.home[p.id] = np.reshape(p.matrix, (4, 4))
        for f in project.fixtures:
            color = "#56687a" if f.id in ENV_IDS else "#9b6c3a"
            self.add("fixture:"+f.id, _fixture_mesh(f, project.assets), color, edges=True)
            self.home[f.id] = np.reshape(f.placement, (4, 4))
        for p in project.positioners:
            self.add("positioner:"+p.id, _platform(p.kind), "#275276")
        self.wire = v.add_mesh(line([[0, 0, 0], [0, 0, project.cell.stickout_clearance_mm]]),
                               color=GOLD, line_width=3, pickable=False, render=False)
        self.marker = v._annotation(pv.Sphere(radius=6.), GOLD)
        self.marker.SetVisibility(False)
        self.welds = []
        for w in project.welds:
            path = line([p.xyz for p in w.points]).tube(radius=2.4)
            self.welds.append((w.part_id, v.add_mesh(path, color="#027ee5", lighting=False,
                                                    render=False, pickable=False)))
        self.update_home(self.axes_home)
        bounds = np.array([actor.bounds for group in self.actors.values() for actor in group]).reshape(-1, 3, 2)
        lo, hi = bounds[:, :, 0].min(0), bounds[:, :, 1].max(0)
        v.focus = (lo+hi)/2
        v.span = max(hi-lo)*1.07
        v.fixture_actors = {f.id: self.actors["fixture:"+f.id][0] for f in project.fixtures}
        v.fit_points = self.world_points() if any(f.id in ENV_IDS for f in project.fixtures) else None
        v.workshop_floor(lo[2] if v.fit_points is None else v.fit_points[:, 2].min())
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
        links = {k: self.base @ m for k, m in link_transforms(self.kin, q).items()}
        tcp = links["tool_flange"] @ np.reshape(self.project.cell.tcp_matrix, (4, 4))
        self.update(links, tcp, axes, (), None)

    def pose(self, frame):
        self.update(frame.link_matrices, frame.tcp_matrix, frame.positioner_joints,
                    frame.diagnostics, frame.segment_index)

    def update(self, links, tcp, axes, diagnostics, segment):
        v = self.v
        hit = {key for d in diagnostics if d.code == PE_COLLISION for key in d.detail["pair"]}
        visible_parts = {p.id for p in self.project.parts if p.visible}
        platforms = {p.id: _positioner_pose(p, self.parents[p.parent], axes[p.id])
                     for p in self.project.positioners}
        deltas = {k: m @ np.linalg.inv(self.zero[k]) for k, m in platforms.items()}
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
        for part, actor in self.welds:
            actor.user_matrix = deltas.get(self.mounts.get(part), np.eye(4))
            actor.visibility = v.show_paths and not self.paths
        for idx, actor, color in self.paths:
            actor.SetVisibility(v.show_paths)
            active = idx == segment
            rgb = GOLD if active and color != RED else color
            actor.GetProperty().SetColor(*pv.Color(rgb).float_rgb)
            actor.GetProperty().SetOpacity(1. if active or color == RED else .65)
        self.marker.SetVisibility(v.show_paths and segment is not None and bool(links))
        self.marker.SetPosition(*tcp[:3, 3])
        self.marker.GetProperty().SetColor(*pv.Color(RED if hit else GOLD).float_rgb)
        v.renderer.ResetCameraClippingRange()
        v.render()
