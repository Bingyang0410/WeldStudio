"""Offline geometric sampling and illustrative heat screening. No controller or sensor I/O."""
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from weldstudio.welds.process_library import load_builtin_process_library


SCAN_NOTE = "离线仿真估算 · 正交虚拟相机，仅统计工件自遮挡，不替代外部点云配准。"
LASER_NOTE = "离线仿真 / RANSAC 截面拟合估算 · 焊长中点单截面，非实机传感器测量。"
HEAT_NOTE = "离线经验估算，非实测金相熔深，现场须以 WPS 工艺评定为准。"
BAND_NOTE = ("参考 IACS UR W28 常规热输入评定的相对范围思路，以内置示例工艺同焊位和板厚档的"
             "名义 Q × 0.75～1.25 绘制筛查带。非船级社规定的绝对限值，无材质、冲击或硬度评定效力。")
VIEWS = (("顶视", (0, 0, 1)), ("前斜", (0, -1, .7)), ("后斜", (0, 1, .7)),
         ("左斜", (-1, 0, .7)), ("右斜", (1, 0, .7)))


def _unit(vec):
    n = np.linalg.norm(vec)
    if not np.isfinite(n) or n < 1e-10:
        raise ValueError("截面方向退化")
    return np.asarray(vec)/n


def world_triangles(project, geometry):
    if not project.parts:
        raise ValueError("缺少工件网格")
    return np.concatenate([geometry[p.id].world_mesh(p).triangles for p in project.parts])


def _triangles(mesh):
    tri = np.asarray(getattr(mesh, "triangles", mesh), dtype=float)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not len(tri) or not np.isfinite(tri).all():
        raise ValueError("需要有效的世界坐标三角面片")
    return tri


def _visible(tri, points, direction):
    """Test orthographic rays at area-uniform surface probes, including inter-part occlusion."""
    z = _unit(direction)
    x = _unit(np.cross(z, (1, 0, 0) if abs(z[0]) < .9 else (0, 1, 0)))
    axes = np.stack((x, np.cross(z, x), z), axis=1)
    projected = points @ axes
    tree = cKDTree(projected[:, :2])
    seen = np.ones(len(points), bool)
    screen = tri @ axes
    lo, hi = screen.min(1), screen.max(1)
    centers = (lo[:, :2]+hi[:, :2])/2
    radii = np.linalg.norm(hi[:, :2]-centers, axis=1)
    for face, center, radius in zip(screen, centers, radii):
        a, b, c = face
        u, v = b-a, c-a
        det = u[0]*v[1]-u[1]*v[0]
        if abs(det) < 1e-10:
            continue
        ids = np.asarray(tree.query_ball_point(center, radius), dtype=int)
        ids = ids[seen[ids]]
        if not len(ids):
            continue
        dx, dy, dz = (projected[ids]-a).T
        r = (dx*v[1]-dy*v[0])/det
        s = (dy*u[0]-dx*u[1])/det
        behind = (r >= 0) & (s >= 0) & (r+s <= 1) & (dz < r*u[2]+s*v[2]-1e-6)
        seen[ids[behind]] = False
    return seen


def simulate_coarse_3d_scan(mesh, *, sigma_mm=.25, seed=1202, samples=8192):
    tri = _triangles(mesh)
    if not np.isfinite(sigma_mm) or sigma_mm < 0 or samples < 64:
        raise ValueError("粗扫参数无效")
    rng = np.random.default_rng(seed)
    a, b, c = tri.transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    areas = np.linalg.norm(normals, axis=1)/2
    if not areas.sum():
        raise ValueError("没有非退化三角形")
    # Stratified inverse area CDF, then uniform barycentric sampling within each face.
    ids = np.searchsorted(areas.cumsum(), (np.arange(samples)+rng.random(samples))*areas.sum()/samples)
    r, s = rng.random((2, samples, 1))
    r = np.sqrt(r)
    points = (1-r)*a[ids]+r*(1-s)*b[ids]+r*s*c[ids]
    seen = np.zeros(samples, bool)
    views, clouds, errors = [], [], []
    for name, direction in VIEWS:
        # Exclude exactly edge-on faces even for open, double-sided sheet meshes.
        mask = (abs(normals[ids] @ _unit(direction)) > 2e-9*areas[ids])
        mask &= _visible(tri, points, direction)
        seen |= mask
        noise = rng.normal(0., sigma_mm, (int(mask.sum()), 3))
        clouds.append(points[mask]+noise)
        errors.append(noise)
        views.append(dict(name=name, camera_direction=_unit(direction).tolist(), count=len(noise)))
    cloud, noise = np.concatenate(clouds), np.concatenate(errors)
    if not len(cloud):
        raise ValueError("粗扫未得到可见表面")
    bounds = np.stack((tri.min((0, 1)), tri.max((0, 1))))
    fit = np.stack((cloud.min(0), cloud.max(0)))
    return dict(disclaimer=SCAN_NOTE, seed=seed, views=views, total_points=len(cloud),
                surface_samples=samples, unique_visible=int(seen.sum()), coverage_pct=100*float(seen.mean()),
                coverage_method="按三角形面积等概率抽样，多视角射线可见并集 / 表面样本数",
                bounds_mm=bounds.tolist(), fitted_bounds_mm=fit.tolist(), bounds_delta_mm=(fit-bounds).tolist(),
                bbox_error_mm=float(abs(fit-bounds).max()), sigma_mm=sigma_mm,
                noise_mean_mm=float(noise.mean()), noise_std_mm=float(noise.std()))


def _section(weld):
    xyz = np.array([pt.xyz for pt in weld.points])
    segments = np.diff(xyz, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    mid = lengths.sum()/2
    if mid <= 0:
        raise ValueError("焊缝长度为零")
    i = int(np.searchsorted(lengths.cumsum(), mid))
    t = _unit(segments[i])
    origin = xyz[i]+t*(mid-lengths[:i].sum())
    a = weld.points[i].approach_dir
    if a is None:
        a = weld.approach_dir
    u = _unit(np.cross(t, a))
    v = np.cross(u, t)
    return origin, np.stack((u, v, t), axis=1)


def _wings(tri, origin, axes, reach):
    """Intersect actual triangle edges with the normal plane. Never extend a wing beyond stock."""
    local = (tri-origin) @ axes
    z = local[:, :, 2]
    lines = []
    for face in local[(z.min(1) <= 1e-7) & (z.max(1) >= -1e-7)]:
        if abs(face[:, 2]).max() <= 1e-7:
            continue
        hits = []
        for p, q in zip(face, np.roll(face, -1, axis=0)):
            if abs(p[2]) <= 1e-7:
                hits.append(p[:2])
            elif p[2]*q[2] < 0:
                hits.append((p+(q-p)*(p[2]/(p[2]-q[2])))[:2])
        if len(hits) < 2:
            continue
        a, b = hits[0], max(hits, key=lambda x: np.linalg.norm(x-hits[0]))
        if np.linalg.norm(b-a) < 1e-6:
            continue
        d = _unit(b-a)
        if d[1] < 0:
            d = -d
        foot = a-d*(d@a)
        if np.linalg.norm(foot) > .5 or d[1] < .05:
            continue
        left, right = sorted((d@a, d@b))
        lo, hi = max(0., left), min(reach, right)
        if hi > lo:
            lines.append((d, foot, lo, hi))
    result = []
    for sign in (-1, 1):
        candidates = []
        for d, foot, lo, hi in lines:
            if sign*d[0] <= .04 or lo > .8:
                continue
            # Join only contiguous coplanar intervals across triangulation edges.
            end = hi
            for direction, center, start, stop in sorted(lines, key=lambda a: a[2]):
                if start <= end+1e-4 and direction@d > .99999 and np.linalg.norm(center-foot) < .01:
                    end = max(end, stop)
            if end-lo >= 3.:
                candidates.append((np.linalg.norm(foot)+lo, -end, d, foot, lo, end))
        if not candidates:
            raise ValueError("焊长中点截面缺少可验证的相邻翼板，须复核 CAD 和接头")
        result.append(min(candidates, key=lambda c: c[:2])[2:])
    return result


def _tls(points):
    if len(points) < 6:
        raise ValueError("翼板内点不足")
    center = points.mean(0)
    _, _, vt = np.linalg.svd(points-center, full_matrices=False)
    d = vt[0]
    if center@d < 0:
        d = -d
    n = np.array([-d[1], d[0]])
    return np.r_[n, -n@center], d


def _inliers(points, threshold, rng):
    # Hypotheses do not see the simulated source labels or the nominal angle.
    pairs = rng.integers(len(points), size=(256, 2))
    a, b = points[pairs].transpose(1, 0, 2)
    dx, dy = (b-a).T
    lengths = np.hypot(dx, dy)
    keep = lengths > max(1., 5*threshold)
    if not keep.any():
        raise ValueError("截面未找到有效基线")
    normal = np.stack((-dy, dx), axis=1)[keep]/lengths[keep, None]
    offsets = np.sum(a[keep]*normal, axis=1)
    dist = abs(points @ normal.T - offsets)
    scores = np.minimum(dist, threshold).sum(axis=0)
    return dist[:, scores.argmin()] <= threshold


def fit_groove_ransac(points, *, seed=1205, threshold_mm=.22):
    """Two consensus extractions followed by joint orthogonal least squares refinement."""
    xy = np.asarray(points, dtype=float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 20
            or not np.isfinite(xy).all() or not np.isfinite(threshold_mm) or threshold_mm <= 0):
        raise ValueError("需要有效的二维截面点集")
    rng = np.random.default_rng(seed)
    first = _inliers(xy, threshold_mm, rng)
    if (~first).sum() < 6:
        raise ValueError("未找到第二翼板")
    second = _inliers(xy[~first], threshold_mm, rng)
    labels = np.where(first, 0, -1)
    labels[~first] = np.where(second, 1, -1)
    for _ in range(16):
        models = [_tls(xy[labels == i]) for i in (0, 1)]
        coeff = np.array([m[0] for m in models])
        dist = abs(xy @ coeff[:, :2].T + coeff[:, 2])
        new = np.where(dist.min(1) <= threshold_mm, dist.argmin(1), -1)
        if np.array_equal(labels, new):
            break
        labels = new
    else:
        raise ValueError("截面拟合未收敛")
    if abs(np.linalg.det(coeff[:, :2])) < .08:
        raise ValueError("两翼近似平行，无法稳定求交")
    root = np.linalg.solve(coeff[:, :2], -coeff[:, 2])
    lines = []
    for i, (abc, direction) in enumerate(models):
        distances = (xy[labels == i]-root) @ direction
        if np.median(distances) < 0:
            direction = -direction
            distances = -distances
        lines.append(dict(abc=abc.tolist(), direction=direction.tolist(),
                          end_uv_mm=(root+direction*max(distances)).tolist(),
                          inliers=xy[labels == i].tolist()))
    lines.sort(key=lambda line: line["direction"][0])
    cosine = np.dot(lines[0]["direction"], lines[1]["direction"])
    return dict(lines=lines, outliers=xy[labels < 0].tolist(), root_uv_mm=root.tolist(),
                groove_angle_deg=float(np.degrees(np.arccos(np.clip(cosine, -1., 1.)))),
                inlier_ratio_pct=float(100*np.mean(labels >= 0)), sample_count=len(xy),
                threshold_mm=threshold_mm)


def simulate_laser_groove_ransac(weld, mesh, *, sigma_mm=.07, outlier_ratio=.15, seed=1205,
                                  sample_count=200, span_mm=18.):
    if (not 0 <= outlier_ratio < .45 or not 0 <= sigma_mm < 1 or sample_count < 40
            or not np.isfinite(span_mm) or span_mm < 3.):
        raise ValueError("线激光仿真参数无效")
    origin, axes = _section(weld)
    wings = _wings(_triangles(mesh), origin, axes, span_mm)
    rng = np.random.default_rng(seed)
    outliers = round(outlier_ratio*sample_count)
    left = (sample_count-outliers)//2
    samples = []
    for count, (direction, foot, lo, hi) in zip((left, sample_count-outliers-left), wings):
        segment = np.linspace(max(.25, lo), hi, count)
        samples.append(foot+segment[:, None]*direction+rng.normal(0., sigma_mm, (count, 2)))
    samples.append(rng.uniform((-span_mm, -2.), (span_mm, span_mm), (outliers, 2)))
    xy = rng.permutation(np.concatenate(samples))
    result = fit_groove_ransac(xy, seed=seed+1, threshold_mm=max(.05, 3*sigma_mm))
    uv = np.array(result["root_uv_mm"])
    root = origin+axes[:, :2] @ uv
    result.update(disclaimer=LASER_NOTE, weld_name=weld.name, length_mm=weld.length,
                  sigma_mm=sigma_mm, seed=seed, injected_outliers=outliers, cad_root_uv_mm=[0., 0.],
                  cad_root_xyz_mm=origin.tolist(), root_xyz_mm=root.tolist(), basis_uv=axes[:, :2].T.tolist(),
                  root_error_mm=float(np.linalg.norm(root-origin)), section_at_mm=weld.length/2,
                  cad_angle_deg=float(np.degrees(np.arccos(np.clip(wings[0][0]@wings[1][0], -1., 1.)))))
    return result


@lru_cache(maxsize=1)
def _library():
    return load_builtin_process_library()


def simulate_thermal_penetration(process, thickness_mm, position, *, process_type="GMAW",
                                 thickness_source="默认回退"):
    """Illustrative melting energy balance for carbon steel. No metallurgical certification."""
    if not np.isfinite(thickness_mm) or thickness_mm <= 0 or process_type not in ("GMAW", "FCAW"):
        raise ValueError("板厚或工艺类型无效")
    code = position.split("/")[0]
    pos = {"PB": "PB/2F", "PC": "PC/2G", "PD": "PD/4F", "PF": "PF/3F"}.get(code)
    ref = _library().match(pos, thickness_mm)
    if not ref:
        raise ValueError("超出示例工艺库焊位或板厚分档，需现场 WPS 复核")
    nominal = .8*ref.current_a*ref.voltage_v/(1000*ref.travel_speed_mm_s)
    low, high = nominal*.75, nominal*1.25
    # Assumptions: 10 J/mm³ sensible + latent heat, semi-circular parent-metal melt pool.
    # Fractions and positional multipliers are screening assumptions, not measured coefficients.
    fraction = {"GMAW": .18, "FCAW": .16}[process_type]
    factor = {"PB": 1., "PF": .90, "PC": .95, "PD": .85}[code]
    passes = []
    for spec in process.passes or (None,):
        def value(key):
            x = getattr(spec, key, None)
            return getattr(process, key) if x is None else x

        i, u, v = (value(k) for k in ("current_a", "voltage_v", "speed_mm_s"))
        if not all(np.isfinite(x) and x > 0 for x in (i, u, v)):
            raise ValueError("电流、电压和焊速必须为有限正数")
        q = .8*u*i/(1000*v)
        depth = float(np.sqrt(2*1000*q*fraction*factor/(10*np.pi)))
        ratio = depth/thickness_mm
        state = ("偏高需复核" if q > high or ratio >= .85 else
                 "偏低需复核" if q < low else "合格")
        risk = {"偏高需复核": "烧穿风险", "偏低需复核": "未熔合风险", "合格": "示例范围内"}[state]
        passes.append(dict(name=spec.name if spec else "单道", current_a=i, voltage_v=u, speed_mm_s=v,
                           heat_input_kj_mm=q, penetration_mm=depth, penetration_ratio=ratio,
                           status=state, risk=risk))
    peak = max(passes, key=lambda row: row["heat_input_kj_mm"])
    alerts = sorted({row["risk"] for row in passes if row["status"] != "合格"})
    status = "偏高需复核" if peak["status"] == "偏高需复核" else ("偏低需复核" if alerts else "合格")
    return dict(disclaimer=HEAT_NOTE, reference_note=BAND_NOTE, eta=.8, reference_kj_mm=[low, high],
                reference_process=ref.name, reference_thickness_mm=[ref.thickness_min_mm, ref.thickness_max_mm],
                process_type=process_type, process_name=process.name, thickness_mm=thickness_mm,
                thickness_source=thickness_source, position=pos, passes=passes, pass_count=len(passes),
                formula="Q=0.80 UI/(1000v) kJ/mm，d=√(2×1000Q×母材熔化份额×焊位系数/(10π)) mm，"
                        "假设半圆熔池、熔化焓 10 J/mm³。逐道独立，按最大单道值展示，不累加熔深。",
                melt_fraction=fraction, position_factor=factor, status=status, risks=alerts,
                heat_input_kj_mm=peak["heat_input_kj_mm"], penetration_mm=peak["penetration_mm"],
                penetration_ratio=peak["penetration_ratio"])


def simulate_touch_probe(part, geometry, weld, offset, *, plan=None, noise_mm=0., seed=20261223):
    """Fit only. The read-only tool never applies a correction or starts a job."""
    from weldstudio.correction.touch import simulate_touch_probe as measure, solve_touch_correction
    from weldstudio.sensing import plan_weld_probe
    if plan is None:
        plan = plan_weld_probe(weld, part=part, geometry=geometry, count=32)
    if plan.weld_id != weld.id or weld.part_id != part.id:
        raise ValueError("测量计划与焊缝或工件不匹配")
    targets = plan.as_touch_plan(part.id, part.matrix)
    points = measure(part, geometry, offset, targets, noise_mm=noise_mm, seed=seed)
    detail = solve_touch_correction(targets, points, mode="auto")
    return dict(rms_mm=detail.rms_mm, hit_count=detail.hit_count, converged=detail.converged,
                confidence=detail.result.confidence)


def pendant_state(snapshot):
    return {k: snapshot[k] for k in ("joints", "pose", "status", "checked")}


def coord_preview(solved):
    from weldstudio.robot.jog import limit_margin
    from weldstudio.trajectory.diagnostics import fully_clear
    frames = [f for f in solved.frames if solved.program.segments[f.segment_index].positioner_motion]
    custom = solved.planning_options.get("joint_limits") or {}
    limits = [custom.get(j.name, (j.lower, j.upper)) for j in solved.kin.active]
    margins = [min(limit_margin(f.joints_deg, limits)) for f in frames if f.joints_deg]
    return dict(samples=len(frames), min_margin=min(margins, default=None),
                clear=bool(frames) and fully_clear(solved) and solved.verified_motion == solved.motion_record())


READ_ONLY_TOOLS = {"pendant_state": pendant_state, "coord_preview": coord_preview,
                   "simulate_touch_probe": simulate_touch_probe}
