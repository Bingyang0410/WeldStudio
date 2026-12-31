"""VTK workpiece scene and a synchronized depth-independent inspection layer."""
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Signal, Qt
from vtkmodules.vtkRenderingCore import (vtkRenderer, vtkActor, vtkPolyDataMapper, vtkCellPicker,
                                          vtkBillboardTextActor3D)

from weldstudio.collision.scene import _fixture_mesh
from weldstudio.robot.platforms import ENV_IDS
from weldstudio.robot.layout import bearing_surface, compute_reach_envelope, rail_geometry
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from weldstudio.collision.torch import envelopes, oriented_stations, pose, work_frame
from weldstudio.welds.weave import pattern_for, sample_weave, envelope_polygon, lateral_frames

RED, GREEN, BLUE, GOLD = "#ef3545", "#05ad79", "#0063dc", "#eb8a08"
DISABLED = "#a7afb7"


def poly(mesh):
    cells = np.column_stack([np.full(len(mesh.faces), 3), mesh.faces])
    return pv.PolyData(np.array(mesh.vertices), cells)


def line(points):
    data = pv.PolyData()
    data.points = np.asarray(points, dtype=float)
    data.lines = np.r_[len(points), np.arange(len(points))]
    return data


def edge_data(geo, matrix):
    """One polyline cell per topological edge; IDs survive rendering."""
    pts, ids, cells, size = [], [], [], 0
    for i, edge in geo.edges.items():
        n = len(edge.points)
        pts.append(edge.points)
        cells.extend([n, *range(size, size+n)])
        ids.append(i)
        size += n
    data = pv.PolyData()
    data.points = np.vstack(pts) @ matrix[:3, :3].T + matrix[:3, 3]
    data.lines = np.array(cells)
    data.cell_data["edge_id"] = np.asarray(ids)
    return data


class Viewport(QtInteractor):
    picked = Signal(str, str, int)
    weld_picked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent=parent, auto_update=False, multi_samples=4)
        self.setMinimumSize(360, 300)
        self.set_background("#c6d4e4", top="#f4f7fb")
        self.ren_win.SetNumberOfLayers(max(3, self.ren_win.GetNumberOfLayers()))
        self.guides, self.overlay = vtkRenderer(), vtkRenderer()
        for layer, renderer in enumerate((self.guides, self.overlay), 1):
            renderer.SetLayer(layer)
            renderer.InteractiveOff()
            renderer.SetActiveCamera(self.renderer.GetActiveCamera())
            self.ren_win.AddRenderer(renderer)
        self.add_axes(line_width=3, viewport=(0, 0, .14, .19))
        self.camera.parallel_projection = True
        self.pick_mode = "edge"
        self.selection = None
        self.press = None
        self.show_robot = True
        self.robot_mode = False
        self.show_torch = True
        self.show_paths = True
        self.show_frames = self.show_reach = True
        self.frame_actors, self.reach_actors = [], []
        self.carrier_guides = []
        self.track_guides = {}
        self.parts = {}
        self.weld_actors = {}
        self.weave_actors = []
        self.weld_pick_points = {}
        self.fixture_actors = {}
        self.floor_actor = self.grid_actor = None
        self.fit_points = None
        self.articulated_id = None
        self.motion_points = None
        self.tools = []
        self.focus = np.zeros(3)
        self.span = 300.

    def mousePressEvent(self, event):
        self.press = event.position() if event.button() == Qt.LeftButton else None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if self.press is not None and (event.position()-self.press).manhattanLength() < 4:
            s = self.devicePixelRatioF()
            self.pick_at(round(event.position().x()*s), round((self.height()-event.position().y())*s)-1)
        self.press = None

    def _pick_weld(self, x, y, hit_radius_px=None):
        """Screen-space polyline hit test so thin 3D seams remain clickable on large assemblies."""
        if not self.show_paths or not self.weld_pick_points:
            return None
        dpr = max(1., float(self.devicePixelRatioF()))
        radius = (11.*dpr) if hit_radius_px is None else float(hit_radius_px)
        renderer = self.renderer
        target = np.array([float(x), float(y)])
        best = None
        for wid, raw in self.weld_pick_points.items():
            if len(raw) < 2:
                continue
            pts = raw
            if self.robot_mode and wid in self.weld_actors:
                pose = np.asarray(self.weld_actors[wid].user_matrix, dtype=float)
                pts = pts @ pose[:3, :3].T + pose[:3, 3]
            disp = np.empty((len(pts), 3), dtype=float)
            for i, p in enumerate(pts):
                renderer.SetWorldPoint(float(p[0]), float(p[1]), float(p[2]), 1.)
                renderer.WorldToDisplay()
                disp[i] = renderer.GetDisplayPoint()
            a, b = disp[:-1, :2], disp[1:, :2]
            seg = b-a
            denom = np.sum(seg*seg, axis=1)
            t = np.where(denom > 1e-12, np.sum((target-a)*seg, axis=1)/np.maximum(denom, 1e-12), 0.)
            t = np.clip(t, 0., 1.)
            proj = a+seg*t[:, None]
            dists = np.linalg.norm(proj-target, axis=1)
            idx = int(np.argmin(dists))
            dist_px = float(dists[idx])
            if dist_px <= radius:
                depth = float(disp[idx, 2]*(1.-t[idx]) + disp[idx+1, 2]*t[idx])
                key = (dist_px > 3.5*dpr, round(depth, 4), dist_px)
                if best is None or key < best[0]:
                    best = (key, wid)
        return best[1] if best is not None else None

    def pick_at(self, x, y):
        wid = self._pick_weld(x, y)
        if wid is not None:
            self.selection = None
            self.weld_picked.emit(wid)
            return
        picker = vtkCellPicker()
        picker.PickFromListOn()
        picker.SetTolerance(.0005)
        for pid, (surface, _, _) in self.parts.items():
            if pid != self.articulated_id:
                picker.AddPickList(surface)
        if not picker.Pick(x, y, 0, self.renderer):
            self.selection = None
            return
        for pid, (surface, data, edges) in self.parts.items():
            if surface != picker.GetActor():
                continue
            fid = int(data.cell_data["face_id"][picker.GetCellId()])
            if self.pick_mode == "edge":
                if edges is None:
                    return
                # Distance to the actual B-Rep boundary on the visible picked face.
                target = np.asarray(picker.GetPickPosition())
                best = (float("inf"), None)
                face = self.geometry[pid].faces.get(fid)
                indexes = self.edge_cells[pid]
                for eid in (face.edge_ids if face else self.triangle_edges[pid][fid-1]):
                    pts = np.asarray(edges.get_cell(indexes[eid]).points)
                    a, d = pts[:-1], np.diff(pts, axis=0)
                    weight = np.sum((target-a)*d, axis=1)/np.maximum(np.sum(d*d, axis=1), 1e-14)
                    distance = np.linalg.norm(a+d*np.clip(weight[:, None], 0, 1)-target, axis=1)
                    best = min(best, (distance.min(), eid))
                if best[0] > self.camera.parallel_scale*32/max(self.height(), 1):
                    return
                fid = int(best[1])
            self.selection = (pid, self.pick_mode, fid)
            self.picked.emit(*self.selection)
            return

    def orient(self, view="iso"):
        direction, up = {"iso": ((.88, -1.18, 2.58), (0, 0, 1)),
                         "top": ((0, 0, 1), (0, 1, 0)),
                         "front": ((0, -1, 0), (0, 0, 1)),
                         "end": ((1, 0, 0), (0, 0, 1))}[view]
        if self.robot_mode and view == "iso":
            direction = (1.62, -.97, 1.02)
        elif view == "iso" and self.fixture_actors:
            direction = (.86, -1.48, .85)
        elif view == "iso" and any("material" in data.cell_data for _, data, _ in self.parts.values()):
            direction = (0.66, -1.5, .68)
        self.camera_position = (self.focus+self.span*np.array(direction)*3, self.focus, up)
        self.camera.parallel_projection = True
        self.camera.parallel_scale = self.span*max(.605, .69*self.height()/max(1, self.width()))
        if self.fit_points is not None:
            self.fit_workcell(self.fit_points, direction)
        elif not self.robot_mode and self.parts:
            # Fit projected CAD bounds including tall pipes in an oblique view.
            forward = np.asarray(self.camera.direction)
            right = np.cross(forward, self.camera.up)
            right /= np.linalg.norm(right)
            projection = np.column_stack((right*self.height()/max(1, self.width()), np.cross(right, forward)))
            fitted = max(abs((data.points-self.focus) @ projection).max() for _, data, _ in self.parts.values())
            self.camera.parallel_scale = max(self.camera.parallel_scale, 1.08*fitted)
            if self.motion_points is not None:
                self.fit_motion()
        self.renderer.ResetCameraClippingRange()
        self.render()

    def focus_weld(self, weld):
        points = np.asarray([p.xyz for p in weld.points], float)
        actor = self.weld_actors.get(weld.id)
        if self.robot_mode and actor is not None:
            pose = actor.user_matrix
            points = points @ pose[:3, :3].T+pose[:3, 3]
        center = (points.min(0)+points.max(0))*.5
        forward = np.asarray(self.camera.direction)
        up = np.asarray(self.camera.up)
        axis = points[-1]-points[0]
        if abs(axis @ forward) > .94*np.linalg.norm(axis):
            # An end-on view would collapse the seam into a single point.
            forward = np.cross(forward, up)
            forward /= np.linalg.norm(forward)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        relative = points-center
        half_width = abs(relative @ right).max()
        half_height = abs(relative @ up).max()
        aspect = self.height()/max(1, self.width())
        margin = max(4., self.span*.009 if not self.robot_mode else 5.)
        self.camera_position = (center-forward*max(self.span*3, 100.), center, up)
        self.camera.parallel_projection = True
        self.camera.parallel_scale = 1.38*max(half_height+margin, (half_width+margin)*aspect, 12.)
        self.renderer.ResetCameraClippingRange()
        self.render()
        return tuple(center)

    def fit_workcell(self, points, direction):
        # Fit the geometry alone. The oversize floor must not shrink the cell.
        direction = np.asarray(direction)/np.linalg.norm(direction)
        right = np.cross(self.camera.up, direction)
        right /= np.linalg.norm(right)
        basis = np.column_stack([right, np.cross(direction, right), direction])
        projected = points @ basis
        center = basis @ ((projected.min(0)+projected.max(0))/2)
        width, height, _ = np.ptp(projected, axis=0)
        self.camera_position = (center+direction*self.span*3, center, self.camera.up)
        self.camera.parallel_scale = .56*max(1., height, width*self.height()/max(1, self.width()))

    def workshop_floor(self, z):
        # A hidden part or a below-floor obstacle must not move the shop floor.
        supports = [a.bounds[4] for key, a in self.fixture_actors.items() if key in ENV_IDS]
        z = min(supports, default=z)
        self.floor_z = float(z)
        options = dict(center=(*self.focus[:2], z), i_size=self.span*3, j_size=self.span*3)
        floor = pv.Plane(**options, i_resolution=1, j_resolution=1)
        grid = pv.Plane(**options, i_resolution=36, j_resolution=36)
        self.floor_actor = self.add_mesh(floor, color="#d6dce1", opacity=.68, lighting=False,
                                         pickable=False, render=False, reset_camera=False)
        self.grid_actor = self.add_mesh(grid, style="wireframe", color="#73869a", opacity=.32,
                                        lighting=False, pickable=False, render=False, reset_camera=False)

    def fit_motion(self):
        """Fit the entire TCP sweep once, keeping the viewing direction fixed."""
        forward = np.asarray(self.camera.direction)
        right = np.cross(forward, self.camera.up)
        right /= np.linalg.norm(right)
        axes = np.column_stack((right, np.cross(right, forward)))
        points = np.vstack([self.motion_points, *(data.points for _, data, _ in self.parts.values())])
        xy = (points-self.focus) @ axes
        center = self.focus + axes @ ((xy.max(0)+xy.min(0))*.5)
        distance = self.camera.distance
        self.camera_position = (center-forward*distance, center, self.camera.up)
        width, height = np.ptp(xy, axis=0)
        self.camera.parallel_scale = .59*max(height, width*self.height()/max(1, self.width()))

    def _annotation(self, data, color, opacity=1., *, layer=None):
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(data)
        mapper.ScalarVisibilityOff()
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*pv.Color(color).float_rgb)
        actor.GetProperty().SetOpacity(opacity)
        actor.GetProperty().LightingOff()
        actor.PickableOff()
        (self.overlay if layer is None else layer).AddActor(actor)
        return actor

    def _frame_label(self, text, position, color="#193651", offset=(0, 0)):
        actor = vtkBillboardTextActor3D()
        actor.SetInput(text)
        actor.SetPosition(*position)
        actor.SetDisplayOffset(*offset)
        prop = actor.GetTextProperty()
        prop.SetFontFamilyToArial()
        prop.SetFontSize(15)
        prop.BoldOn()
        prop.SetJustificationToCentered()
        prop.SetVerticalJustificationToCentered()
        prop.SetColor(*pv.Color(color).float_rgb)
        prop.SetBackgroundColor(.98, .99, 1.)
        prop.SetBackgroundOpacity(.88)
        actor.PickableOff()
        actor.UseBoundsOff()
        self.guides.AddActor(actor)
        self.frame_actors.append(actor)

    def _triad(self, title, origin, basis):
        # Clamp triad size so large/far-coordinate scenes never inflate axes over the workpiece.
        length = max(60., min(260., self.span*.045))
        for axis, direction, color in zip("XYZ", basis.T, ("#ed3446", "#00975e", "#1673ff")):
            arrow = pv.Arrow(start=origin, direction=direction, tip_length=.22,
                             tip_radius=.042, shaft_radius=.012, scale=length)
            self.frame_actors.append(self._annotation(arrow, color, layer=self.guides))
            self._frame_label(axis, origin+direction*length*1.12, color)
        offset = (0, -44 if title == "Robot Base" else -28)
        if title.startswith("Arm-"):
            offset = (-78, -20) if basis[2, 2] < 0 else (-30, -56)
        elif title == "WCS / Table":
            offset = (-46, -34)
        self._frame_label(" "+title+" ", origin, offset=offset)

    def draw_guides(self, project, kin=None, *, kins=None):
        """Independent of path, picking, camera fitting and collision geometry."""
        self.guides.RemoveAllViewProps()
        self.frame_actors.clear()
        self.reach_actors.clear()
        self.carrier_guides.clear()
        self.track_guides.clear()
        if not project.parts and not project.fixtures and not project.robots:
            return
        surface = bearing_surface(project)
        origin = np.array([*surface.center_xy, surface.top_z])
        merged = surface.holder_fixture is not None and np.linalg.norm(origin) < 1e-6
        self._triad("WCS / Table" if merged else "WCS", np.zeros(3), np.eye(3))
        if surface.holder_fixture and not merged:
            basis = np.reshape(surface.holder_fixture.placement, (4, 4))[:3, :3]
            self._triad("Table", origin, basis)
        arms = kins if kins is not None else kin
        if isinstance(arms, dict):
            arms = list(arms.values())
        if not isinstance(arms, (tuple, list)):
            arms = [arms]
        for i, chain in enumerate(arms, 1):
            self._arm_guides(project, chain, surface, i, len(arms) > 1)
        self.update_guides()

    def _arm_guides(self, project, kin, surface, slot, dual):
        outer, sweet = ("#00867e", "#32a893") if slot == 2 else ("#27639e", "#00878c")
        if dual and slot == 1:
            sweet = "#5f8fbd"
        moving = []
        start = len(self.reach_actors)
        track = next((p for p in project.positioners if kin and p.carries_robot == kin.model.id
                      and p.kind == "linear_track"), None)
        if project.robots:
            base = np.reshape(kin.model.base_matrix if kin else project.robots[0].base_matrix, (4, 4))
            first = len(self.frame_actors)
            self._triad(f"Arm-{slot} Base" if dual else "Robot Base", base[:3, 3], base[:3, :3])
            if track:
                moving.extend(self.frame_actors[first:])
        if kin:
            env = compute_reach_envelope(kin, surface.top_z)
            t = np.linspace(0., 2*np.pi, 361)
            unit = np.column_stack((np.cos(t), np.sin(t)))
            for radius, color, width in ((env.max_radius_mm, outer, 2.4),
                                         (env.sweet_outer_mm, sweet, 2.1),
                                         (env.sweet_inner_mm, sweet, 2.1),
                                         (env.dead_radius_mm, "#b87630", 1.8)):
                if radius <= 0.:
                    continue
                xy = unit*radius+env.shoulder_world_mm[:2]
                data = line(np.column_stack((xy, np.full(len(t), surface.top_z+1.5))))
                actor = self.add_mesh(data, color=color, opacity=.78, line_width=width, lighting=False,
                                      pickable=False, reset_camera=False, render=False)
                actor.UseBoundsOff()
                self.reach_actors.append(actor)
            if track:
                moving.extend(self.reach_actors[start:])
                direction, shoulder, limits = rail_geometry(project, kin)
                ends = shoulder+limits[:, None]*direction
                rail = base[:3, 3]+limits[:, None]*direction
                self._rail_line(rail, "#df9027")
                angle = np.arctan2(direction[1], direction[0])
                arc = angle+np.linspace(-np.pi/2, np.pi/2, 121)
                for radius, color in ((env.max_radius_mm, outer), (env.sweet_outer_mm, sweet)):
                    if radius <= 0:
                        continue
                    offsets = radius*np.column_stack((np.cos(arc), np.sin(arc)))
                    outline = np.vstack([ends[1, :2]+offsets, ends[0, :2]-offsets, ends[1, :2]+offsets[0]])
                    self._rail_line(np.column_stack((outline, np.full(len(outline), surface.top_z+1.5))), color)
                self.track_guides[track.id] = moving
                self.carrier_guides.extend(moving)

    def _rail_line(self, points, color):
        actor = self._annotation(line(points), color, .72, layer=self.guides)
        actor.GetProperty().SetLineWidth(2.)
        actor.UseBoundsOff()
        self.reach_actors.append(actor)

    def move_carrier_guides(self, delta, track_id=None):
        transform = vtkMatrix4x4()
        transform.DeepCopy(tuple(delta.ravel()))
        for actor in self.track_guides.get(track_id, ()) if track_id else self.carrier_guides:
            actor.SetUserMatrix(transform)

    def update_guides(self):
        for group, visible in ((self.frame_actors, self.show_frames), (self.reach_actors, self.show_reach)):
            for actor in group:
                actor.SetVisibility(visible)

    def show_probe(self, plan):
        for actor in getattr(self, "probe_actors", []):
            self.remove_actor(actor, render=False, reset_camera=False)
        self.probe_actors = []
        if plan:
            for point in plan.contact_points:
                for mesh, color in ((pv.Sphere(radius=3., center=point.xyz), RED),
                                    (pv.Sphere(radius=2.5, center=point.origin), GREEN),
                                    (pv.Line(point.xyz, point.origin).tube(radius=.55), GOLD)):
                    self.probe_actors.append(self.add_mesh(mesh, color=color, render=False, pickable=False))
        self.render()

    def draw_weave(self, project, weld, *, robot=False):
        from weldstudio.trajectory.program import pass_weld, process_for
        if not weld.enabled or weld.needs_recompute:
            return
        process = process_for(project, weld)
        for spec in process.passes:
            try:
                pattern = pattern_for(process, spec)
                if pattern is None:
                    continue
                seam = pass_weld(weld, spec)
                samples = sample_weave(seam.points, pattern, lateral_frames(seam))
            except ValueError:
                continue
            coords = [s.xyz for s in samples if not s.dwell]
            polygon = envelope_polygon(samples)
            n = len(coords)
            faces = [[4, i, i+1, 2*n-2-i, 2*n-1-i] for i in range(n-1)]
            band = pv.PolyData(np.asarray(polygon), np.asarray(faces))
            for mesh, color, opacity in ((band, "#16cacf", .46),
                                          (line(coords).tube(radius=.15), "#f45913", 1.)):
                if robot:
                    # The preview lies on the joint faces. Render it as an
                    # annotation so the part cannot occlude the envelope.
                    actor = pv.Actor(mapper=pv.DataSetMapper(dataset=mesh))
                    actor.mapper.scalar_visibility = False
                    actor.prop.color = color
                    actor.prop.opacity = opacity
                    actor.prop.lighting = False
                    actor.pickable = False
                    self.overlay.AddActor(actor)
                else:
                    actor = self._annotation(mesh, color, opacity)
                self.weave_actors.append((weld, actor))

    def _path(self, weld, report, active):
        radius = self.span*(.005 if active else .0038)
        coords = np.array([p.xyz for p in weld.points])
        self.weld_pick_points[weld.id] = coords
        base = GREEN if report else (BLUE if active else "#009fbd")
        if not weld.enabled:
            self.weld_actors[weld.id] = self._annotation(line(coords).tube(radius=self.span*.0028),
                                                          DISABLED, .78)
            if active:
                self._annotation(line(coords).tube(radius=self.span*.0052), GOLD, .55)
            return
        self.weld_actors[weld.id] = self._annotation(line(coords).tube(radius=radius, n_sides=12), base)
        if active:
            self._annotation(line(coords).tube(radius=radius*1.48, n_sides=12), GOLD, .42)
        if report:
            for a, b in zip(report.samples, report.samples[1:]):
                if (a.hits or b.hits) and a.xyz != b.xyz:
                    self._annotation(line([a.xyz, b.xyz]).tube(radius=radius*1.3), RED)
        if len(coords) > 4 and np.allclose(coords[0], coords[-1]):
            for i in np.linspace(0, len(coords)-1, 4, endpoint=False, dtype=int):
                direction = np.array(weld.points[i].direction)
                length = min(self.span*.069, weld.length*.07)
                self._annotation(pv.Arrow(start=coords[i]-direction*length*.5, direction=direction,
                                          tip_length=.65, tip_radius=.23, shaft_radius=.072, scale=length), base)
            return
        for i in [0, -1]:
            self._annotation(pv.Sphere(radius=radius*1.65, center=coords[i]), base)
        t = np.diff(coords, axis=0)
        i = np.argmax(np.linalg.norm(t, axis=1))
        length = min(np.linalg.norm(t[i])*.28, self.span*.096)
        self._annotation(pv.Arrow(start=coords[i]+t[i]*(.76 if active else .10), direction=t[i],
                                  tip_length=.56, tip_radius=.20, shaft_radius=.058, scale=length), base)

    def _preview(self, project, weld, report, selected_index):
        if report:
            sample = report.samples[selected_index] if selected_index is not None else (
                report.conflicts[len(report.conflicts)//2] if report.conflicts
                else report.samples[len(report.samples)//2])
            matrix = np.reshape(sample.matrix, (4, 4))
            color = RED if sample.hits else GREEN
        else:
            points = list(oriented_stations(weld, max(weld.length/10, .1)))
            _, xyz, tangent, approach = points[len(points)//2]
            matrix = pose(project.cell, weld, xyz, tangent, work_frame(project, weld), approach)
            color = "#275580"
        for i, shape in enumerate(envelopes(project.cell).values()):
            data = poly(shape.apply_transform(matrix))
            self.tools.append(self.add_mesh(data, color=color if report or i != 1 else "#7890ac",
                                            smooth_shading=True, split_sharp_edges=True,
                                            specular=.34, ambient=.32, pickable=False, render=False))
        self.add_mesh(line([matrix[:3, 3], matrix[:3, 3]+matrix[:3, 2]*project.cell.stickout_clearance_mm]),
                      line_width=3, color="#d6903b", render=False, pickable=False)

    def draw(self, project, geometry, active=None, reports=None, sample=None, reset=False,
             *, preview=None, kin=None):
        self.robot_mode = False
        self.articulated_id = preview.part.id if preview else None
        self.motion_points = None
        self.renderer.clear_actors()
        self.overlay.RemoveAllViewProps()
        self.parts.clear()
        self.weld_actors.clear()
        self.weave_actors.clear()
        self.weld_pick_points.clear()
        self.tools.clear()
        self.edge_cells, self.triangle_edges = {}, {}
        self.geometry = geometry
        bounds = []
        total_edges = sum(len(geometry[p.id].edges) for p in project.parts if p.visible)
        draw_edges = total_edges <= 25_000
        for p in project.parts:
            if not p.visible:
                continue
            geo = geometry[p.id]
            data = poly(geo.world_mesh(p))
            bounds.extend((data.points.min(0), data.points.max(0)))
            data.cell_data["face_id"] = geo.face_ids
            if p.format in ("hecz", "hemz"):
                data.cell_data["material"] = geo.mesh.visual.face_colors[:, :3]
                if p.id == self.articulated_id:
                    # Keep the full CAD dataset for fit/inspection. Its static face
                    # IDs cannot be picked against the moving link surfaces.
                    self.parts[p.id] = preview.attach(p), data, None
                    continue
                style = dict(scalars="material", rgb=True, preference="cell")
            else:
                style = dict(color="#95abc1")
            actor = self.add_mesh(data, **style, ambient=.37, diffuse=.68, specular=.15,
                                  pickable=True, render=False, reset_camera=False)
            edges = None
            if geo.edges and draw_edges:
                edges = edge_data(geo, np.reshape(p.matrix, (4, 4)))
                self.edge_cells[p.id] = {key: i for i, key in enumerate(geo.edges)}
                if geo.shape is None:
                    self.triangle_edges[p.id] = geo.mesh.edges_unique_inverse.reshape(-1, 3)+1
                self.add_mesh(edges, color="#354d68", line_width=1.4, pickable=False,
                              opacity=.84 if geo.shape is not None else .18, render=False)
            self.parts[p.id] = actor, data, edges

        self.fixture_actors.clear()
        self.floor_actor = self.grid_actor = self.fit_points = None
        for fixture in project.fixtures:
            mesh = _fixture_mesh(fixture, project.assets)
            mesh.apply_transform(np.reshape(fixture.placement, (4, 4)))
            data = poly(mesh)
            bounds.extend(mesh.bounds)
            color = "#56687a" if fixture.id in ENV_IDS else "#9b6c3a"
            actor = self.add_mesh(data, color=color, ambient=.35, diffuse=.7,
                                  specular=.18, pickable=False, render=False, reset_camera=False)
            self.fixture_actors[fixture.id] = actor
            self.add_mesh(data.extract_feature_edges(feature_angle=38), color="#2c3b4a",
                          line_width=1.2, render=False, pickable=False, reset_camera=False)

        for w in project.welds:
            bounds.extend(p.xyz for p in w.points)
        if bounds:
            lo, hi = np.min(bounds, axis=0), np.max(bounds, axis=0)
            self.focus = (lo+hi)/2
            self.span = max(1., max(hi-lo))
            if self.fixture_actors:
                self.fit_points = np.vstack([data.points for _, data, _ in self.parts.values()] +
                                            [a.mapper.dataset.points for a in self.fixture_actors.values()] +
                                            [np.asarray([pt.xyz for pt in w.points]) for w in project.welds if w.points])
                self.workshop_floor(self.fit_points[:, 2].min())
            else:
                self.workshop_floor(lo[2])
        self.draw_guides(project, kin)
        if preview:
            preview.annotate()
        if self.selection and self.selection[0] in self.parts and self.selection[0] != self.articulated_id:
            pid, kind, key = self.selection
            _, data, edges = self.parts[pid]
            if kind == "face":
                face = data.extract_cells(np.flatnonzero(geometry[pid].face_ids == key))
                self._annotation(face.extract_surface(algorithm="dataset_surface"), GOLD, .56)
            elif edges is not None and pid in self.edge_cells and key in self.edge_cells[pid]:
                pts = edges.get_cell(self.edge_cells[pid][key]).points
                self._annotation(line(pts).tube(radius=self.span*.0065), GOLD)
        reports = reports or {}
        for w in project.welds:
            if self.show_paths:
                self.draw_weave(project, w)
                self._path(w, reports.get(w.id), w is active and (w.enabled or not project.active_setup_id))
            if self.show_torch and w is active and w.enabled and not w.needs_recompute:
                self._preview(project, w, reports.get(w.id), sample)
        if reset:
            self.orient()
        else:
            self.renderer.ResetCameraClippingRange()
            self.render()
