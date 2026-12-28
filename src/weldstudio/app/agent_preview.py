"""GUI-thread preview transaction. No preview data is bound to the live Project."""
from copy import deepcopy

import numpy as np

from weldstudio.trajectory.dual_plan import DualSolvedTrajectory
from .viewport import line


class Preview:
    def __init__(self, w):
        st, v = w.station, w.viewport
        self.win = w
        self.source = w.project, w.geometry, w.path, w.dirty
        self.selection = w.selected
        self.arms = list(st.kins.values())
        self.constraints = deepcopy((st.axes, st.limits, st.dual_strategy))
        self.solved = st.timeline.solved
        self.time = st.timeline.frame.t_s if st.timeline.frame else 0.
        self.camera = v.camera_position, v.camera.parallel_scale, v.camera.parallel_projection
        self.paths = v.show_paths
        self.swapped = self.visible = False
        self.stage = None
        self.traces = {}
        self.checked = set()

    def install(self, prepared):
        project, geometry = prepared
        self.swapped = True
        self.win.set_project(project, prepared_geometry=geometry)

    def display(self, event):
        w, st, v = self.win, self.win.station, self.win.viewport
        if not st.view:
            return
        self.visible = True
        self.stage = event["stage"]
        self.stage_project = event["project"]
        for trace in self.traces.values():
            v.overlay.RemoveActor(trace)
        self.traces.clear()
        project, solved = event["project"], event["trajectory"]
        st.timeline.pause()
        st.panel.load(None, None)
        v.show_paths = True
        st.view.set_path(None)
        st.view.dual_assignment = None
        st.view.home_hits = ()
        st.view.replace_welds(project)
        active = next((a for a in project.welds if a.enabled), None)
        st.view.set_active_weld(active.id if active else None)
        st.view.update_home(st.axes)
        if solved:
            st.view.set_path(solved)
            st.panel.load(None if isinstance(solved, DualSolvedTrajectory) else solved.program, solved)
            if active:
                w.agent_workspace.seek_weld(active.id)
        elif self.stage == "identify" and w.agent_workspace.run.execution_mode == "gates":
            self.fit_candidates()
            # A thin x-ray line keeps the far side of a rib visible during review.
            self.traces = {wid: v._annotation(line(points), "#027ee5")
                           for wid, points in v.weld_pick_points.items()}
        elif self.stage == "sequence" and w.agent_workspace.run.execution_mode == "gates":
            v.orient()

    def review_scope(self, rows):
        """Rebuild from the unedited event so undo also restores picking and far-side traces."""
        st, v = self.win.station, self.win.viewport
        project = deepcopy(self.stage_project)
        scope = {r["weld_id"]: r for r in rows}
        project.welds[:] = [w for w in project.welds if w.id in scope]
        for weld in project.welds:
            row = scope[weld.id]
            weld.enabled = row["enabled"]
            if row.get("flipped"):
                weld.flip()
            weld.work_angle_deg = row["work_angle_deg"]
            weld.travel_angle_deg = row["travel_angle_deg"]
        for actor in self.traces.values():
            v.overlay.RemoveActor(actor)
        st.view.replace_welds(project)
        st.view.update_home(st.axes)
        self.traces = {wid: v._annotation(line(points), "#027ee5")
                       for wid, points in v.weld_pick_points.items()}

    def mark(self, ids=None):
        """Highlight review rows without mutating the event, source, or worker copy."""
        if ids is not None:
            self.checked = ids
        view = self.win.station.view
        for weld, actor in view.welds:
            key = weld.id
            selected = view.active_weld_id == key
            enabled = key in self.checked
            color = "#ed8900" if selected else "#027ee5" if enabled else "#788490"
            actor.prop.color = color
            actor.prop.opacity = 1. if enabled else .45
            if key in self.traces:
                prop = self.traces[key].GetProperty()
                prop.SetColor(*actor.prop.color.float_rgb)
                prop.SetOpacity(1. if enabled else .4)
                prop.SetLineWidth(5 if selected else 3)
        self.win.viewport.render()

    def fit_candidates(self):
        v = self.win.viewport
        if v.weld_pick_points:
            points = np.concatenate(list(v.weld_pick_points.values()))
            v.camera.up = (0., 0., 1.)
            v.camera.parallel_projection = True
            v.fit_workcell(points, (1.6, -3.8, 2.2))
            v.camera.parallel_scale = max(36., v.camera.parallel_scale*1.24)
            v.renderer.ResetCameraClippingRange()
            v.render()

    def restore(self):
        w, st, v = self.win, self.win.station, self.win.viewport
        v.show_paths = self.paths
        if not self.swapped and not self.visible:
            return
        p, geometry, path, dirty = self.source
        st.timeline.pause()
        if self.swapped:
            w.set_project(p, path, prepared_kin=self.arms, prepared_geometry=geometry)
            st.axes, st.limits, st.dual_strategy = self.constraints
            w.select(*self.selection)
            w.modified(dirty)
        if st.kin:
            st.rebuild()
            if self.swapped and self.solved:
                st.show_result(self.solved)
            else:
                solved = self.solved
                st.view.set_path(solved)
                st.panel.load(solved.program if solved and not isinstance(solved, DualSolvedTrajectory) else None,
                              solved)
            if self.solved:
                st.timeline.seek(self.time)
            st.draw()
        position, scale, projection = self.camera
        v.camera_position = position
        v.camera.parallel_projection = projection
        v.camera.parallel_scale = scale
        v.renderer.ResetCameraClippingRange()
        v.render()
