"""VTK workpiece scene and a synchronized depth-independent inspection layer."""
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import Signal, Qt
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkActor, vtkPolyDataMapper, vtkCellPicker

from weldstudio.collision.scene import _fixture_mesh
from weldstudio.robot.platforms import ENV_IDS
from weldstudio.collision.torch import envelopes, oriented_stations, pose, work_frame

RED, GREEN, BLUE, GOLD = "#ef3545", "#05ad79", "#0063dc", "#eb8a08"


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

    def __init__(self, parent=None):
        super().__init__(parent=parent, auto_update=False, multi_samples=4)
        self.setMinimumSize(360, 300)
        self.set_background("#c6d4e4", top="#f4f7fb")
        self.ren_win.SetNumberOfLayers(max(3, self.ren_win.GetNumberOfLayers()))
        self.overlay = vtkRenderer()
        self.overlay.SetLayer(1)
        self.overlay.InteractiveOff()
        self.overlay.SetActiveCamera(self.renderer.GetActiveCamera())
        self.ren_win.AddRenderer(self.overlay)
        self.add_axes(line_width=3, viewport=(0, 0, .14, .19))
        self.camera.parallel_projection = True
        self.pick_mode = "edge"
        self.selection = None
        self.press = None
        self.show_robot = True
        self.robot_mode = False
        self.show_torch = True
        self.show_paths = True
        self.parts = {}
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

    def pick_at(self, x, y):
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

    def _annotation(self, data, color, opacity=1.):
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(data)
        mapper.ScalarVisibilityOff()
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*pv.Color(color).float_rgb)
        actor.GetProperty().SetOpacity(opacity)
        actor.GetProperty().LightingOff()
        actor.PickableOff()
        self.overlay.AddActor(actor)
        return actor

    def _path(self, weld, report, active):
        radius = self.span*(.005 if active else .0038)
        coords = np.array([p.xyz for p in weld.points])
        base = GREEN if report else (BLUE if active else "#009fbd")
        self._annotation(line(coords).tube(radius=radius, n_sides=12), base)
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
             *, preview=None):
        self.robot_mode = False
        self.articulated_id = preview.part.id if preview else None
        self.motion_points = None
        self.renderer.clear_actors()
        self.overlay.RemoveAllViewProps()
        self.parts.clear()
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
                self._path(w, reports.get(w.id), w is active)
            if self.show_torch and w is active and not w.needs_recompute:
                self._preview(project, w, reports.get(w.id), sample)
        if reset:
            self.orient()
        else:
            self.renderer.ResetCameraClippingRange()
            self.render()
