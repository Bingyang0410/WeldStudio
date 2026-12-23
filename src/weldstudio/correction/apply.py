"""Apply an offset once to a connected set of weld roots and parts."""
from copy import deepcopy

from weldstudio.core.models import CorrectionResult, Project, WeldError
from weldstudio.welds.creator import transform_weld
from .common import matrix, result


def apply_correction(project, correction: CorrectionResult, *, weld_ids=None, part_ids=None) -> Project:
    """Return a private copy. Shared part references move together; fixtures stay fixed."""
    if not isinstance(correction, CorrectionResult):
        raise WeldError("ERR_CORRECTION", "需要 CorrectionResult")
    result(correction.offset_matrix, correction.method, correction.confidence)
    delta = matrix(correction.offset_matrix)
    selected, moved = correction_targets(project, weld_ids, part_ids)
    corrected = deepcopy(project)
    for part in corrected.parts:
        if part.id in moved:
            part.matrix = tuple((delta @ matrix(part.matrix)).ravel().tolist())
    for weld in corrected.welds:
        if weld.id in selected:
            transform_weld(weld, tuple(delta.ravel().tolist()))
    return corrected


def correction_targets(project, weld_ids=None, part_ids=None):
    parts = {p.id for p in project.parts}
    welds = {w.id for w in project.welds}
    if weld_ids is None and part_ids is None:
        selected, moved = welds.copy(), parts.copy()
    else:
        selected = {weld_ids} if isinstance(weld_ids, str) else set(weld_ids or ())
        moved = {part_ids} if isinstance(part_ids, str) else set(part_ids or ())
    if not selected <= welds or not moved <= parts:
        raise WeldError("ERR_REFERENCE", "未知纠偏目标")
    changed = True
    while changed:
        count = len(selected)+len(moved)
        for weld in project.welds:
            refs = set(weld.part_ids)
            if weld.part_id is not None:
                refs.add(weld.part_id)
            if weld.id in selected or refs & moved:
                selected.add(weld.id)
                moved.update(refs)
        changed = len(selected)+len(moved) > count
    if not moved <= parts:
        raise WeldError("ERR_REFERENCE", "焊缝关联部件不存在")
    return selected, moved
