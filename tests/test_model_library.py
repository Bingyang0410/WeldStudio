"""Tests for the clean-room user 3D model library and desktop LibraryDialog UI."""
from pathlib import Path

import pytest
from PySide6.QtCore import Qt

from weldstudio import EXAMPLES
from weldstudio.app.library_dialog import LibraryDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.core.model_library import (
    add_library_item, delete_library_item, library_item_file, list_library_items,
    read_library_thumbnail, resolve_model_lib_dir,
)
from weldstudio.core.models import WeldError
from weldstudio.robot.robot_lib import iaii_cas_root


def test_user_model_library_crud(tmp_path, monkeypatch):
    _check_crud(tmp_path, monkeypatch, EXAMPLES/"t_joint_assembly.step", "step")


def test_user_model_library_iges_crud(tmp_path, monkeypatch, iaii_assets):
    _check_crud(tmp_path, monkeypatch, iaii_assets/"cad_samples/Test04.igs", "igs")


def _check_crud(tmp_path, monkeypatch, sample, expected_format):
    monkeypatch.setenv("WELDSTUDIO_MODEL_LIB_DIR", str(tmp_path))
    assert resolve_model_lib_dir() == tmp_path
    assert list_library_items() == []

    item = add_library_item(
        EXAMPLES / "l_bracket.step",
        name="L型角钢示例",
        category="workpiece",
        notes="测试入库",
        generate_thumbnail=False,
    )
    assert item.name == "L型角钢示例"
    assert item.category == "workpiece"
    assert item.format == "step"
    assert item.faces == 12 and item.solids == 2
    assert library_item_file(item).is_file()
    assert read_library_thumbnail(item.id) is None

    item2 = add_library_item(sample, category="fixture", generate_thumbnail=False)
    assert item2.format == expected_format and item2.triangles > 0

    all_items = list_library_items()
    assert {x.id for x in all_items} == {item.id, item2.id}
    assert [x.id for x in list_library_items(category="fixture")] == [item2.id]

    assert delete_library_item(item.id) is True
    assert delete_library_item(item.id) is False
    assert [x.id for x in list_library_items()] == [item2.id]


def test_user_model_library_rejects_bad_inputs(tmp_path):
    bad = tmp_path / "note.txt"
    bad.write_text("hello", encoding="utf-8")
    with pytest.raises(WeldError, match="ERR_LIBRARY"):
        add_library_item(bad, root=tmp_path)
    with pytest.raises(WeldError, match="ERR_LIBRARY"):
        add_library_item(EXAMPLES / "l_bracket.step", category="unknown", root=tmp_path)
    with pytest.raises(WeldError, match="ERR_LIBRARY"):
        delete_library_item("../escape", root=tmp_path)


@pytest.fixture
def library_dialog(qtbot, tmp_path):
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    qtbot.addWidget(win, before_close_func=lambda widget: widget.modified(False))
    assert "model_library" in win.actions_by_key

    # Pre-seed one user library item with real thumbnail rendering
    entry = add_library_item(
        EXAMPLES / "l_bracket.step",
        name="我的角钢",
        category="workpiece",
        notes="单元测试",
        root=tmp_path,
        generate_thumbnail=True,
    )

    dlg = LibraryDialog(win, model_lib_root=tmp_path, robot_lib_root=tmp_path/"RobotLib",
                        component_root=iaii_cas_root()/"components")
    dlg.setAttribute(Qt.WA_DontShowOnScreen, True)
    qtbot.addWidget(dlg)

    # 1. Verify Tab 1 (Asset Database Browser) populates all discovered branches
    top_titles = [dlg.asset_tree.topLevelItem(i).text(0) for i in range(dlg.asset_tree.topLevelItemCount())]
    assert any("CAD 模型样例" in t for t in top_titles)
    assert any("机器人组件库" in t for t in top_titles)
    assert any("设备与工作站组件" in t for t in top_titles)
    assert any("品牌脚本目录" in t for t in top_titles)
    return win, dlg, entry


def test_library_dialog_displays_databases_thumbnails_and_imports(iaii_assets, library_dialog):
    win, dlg, _ = library_dialog

    def find_leaf(predicate):
        def walk(node):
            if node.childCount() == 0:
                payload = node.data(0, Qt.UserRole)
                if payload and predicate(node, payload):
                    return node
                return None
            for idx in range(node.childCount()):
                hit = walk(node.child(idx))
                if hit is not None:
                    return hit
            return None

        for i in range(dlg.asset_tree.topLevelItemCount()):
            hit = walk(dlg.asset_tree.topLevelItem(i))
            if hit is not None:
                return hit
        return None

    # 2. Selecting a valid .hecz component loads its real thumbnail & members
    abb_leaf = find_leaf(lambda n, p: p[0] == "component" and p[1].suffix.lower() == ".hecz" and "ABB" in str(p[1]))
    assert abb_leaf is not None
    dlg.asset_tree.setCurrentItem(abb_leaf)
    assert dlg.asset_preview.pixmap() is not None and not dlg.asset_preview.pixmap().isNull()
    assert "容器头校验通过" in dlg.asset_badge.text()

    # 3. Selecting the truncated KR120_R3500_press.hecz shows error badge cleanly without crash
    bad_leaf = find_leaf(lambda n, p: p[0] == "component" and p[1].name == "KR120_R3500_press.hecz")
    assert bad_leaf is not None
    dlg.asset_tree.setCurrentItem(bad_leaf)
    assert "损坏" in dlg.asset_badge.text()
    assert "ERR_PACKAGE" in dlg.asset_info.toPlainText()

    # 4. Search filtering works cleanly
    dlg.asset_search.setText("Test04")
    test04_leaf = find_leaf(lambda n, p: p[0] == "cad" and p[1].name == "Test04.igs")
    assert test04_leaf is not None and not test04_leaf.isHidden()
    dlg.asset_tree.setCurrentItem(test04_leaf)
    assert dlg.btn_asset_import.isEnabled()

    # 5. Importing IGES CAD sample from Asset Library loads into MainWindow
    dlg._import_selected_asset(xcaf=False)
    assert any(p.name == "Test04.igs" for p in win.project.parts)


def test_user_library_thumbnail_and_import(library_dialog):
    win, dlg, entry = library_dialog
    dlg.tabs.setCurrentIndex(1)
    assert dlg.user_tree.topLevelItemCount() == 1
    assert dlg.user_tree.topLevelItem(0).text(0) == entry.name
    if entry.has_thumbnail:
        assert dlg.user_preview.pixmap() is not None and not dlg.user_preview.pixmap().isNull()
    dlg._import_selected_user_item(xcaf=False)
    assert any(p.format == "step" and Path(p.name).suffix == ".step" for p in win.project.parts)
