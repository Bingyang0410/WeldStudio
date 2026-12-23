import re

from ..base import ExportResult


def identifier(raw, length):
    """ASCII identifiers only. Never copy untrusted names into free-form instructions."""
    clean = re.sub("[^A-Za-z0-9_]+", "_", raw).strip("_").upper() or "WELD"
    if not clean[0].isalpha():
        clean = "W_"+clean
    return clean[:length]


def result(plugin, ir, name, lines, warnings=(), **metadata):
    text = "\r\n".join(lines)+"\r\n"
    notes = list(ir.warnings)
    if name != ir.program_name:
        notes.append(f"程序名已规范化为 {name}")
    notes.extend(warnings)
    metadata.update(point_count=len(ir.points), source_status=ir.source_status, unsafe=ir.unsafe,
                    code_counts=ir.code_counts, program_name=name)
    return ExportResult(plugin.plugin_id, plugin.display_name, name+plugin.file_extension,
                        text.encode("ascii"), text, "ascii", plugin.is_complete, tuple(notes), metadata)


def draft_lines(ir):
    if ir.unsafe:
        yield "!!! UNSAFE DRAFT !!!"
        yield "SIMULATION ONLY - NEVER RUN"
        for key, n in sorted(ir.code_counts.items()):
            yield f"{re.sub('[^A-Z_0-9]', '_', key)}={n}"
