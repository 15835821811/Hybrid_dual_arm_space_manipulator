"""Delivery-only checks; no model compilation or physical experiment."""
from pathlib import Path

import pytest

from ffgd.v2.spec_reporting import _delivery_sources, _robot_dependency_assets
from ffgd.v2.history import digest


ROOT=Path(__file__).resolve().parents[2]


def test_robot_dependency_assets_follow_actual_urdf_meshdir_and_deduplicate(tmp_path):
    urdf=tmp_path/'dual_arm_space_robot_2026/urdf/dual_arm_space_robot_2026.urdf'
    mesh=urdf.parent.parent/'meshes/软件模型.STL'
    urdf.parent.mkdir(parents=True)
    mesh.parent.mkdir()
    mesh.write_bytes(b'SOFTWARE_FIXTURE_MESH')
    urdf.write_text('<robot><mujoco><compiler meshdir="../meshes"/></mujoco>'
                    '<link><visual><mesh filename="软件模型.STL"/></visual>'
                    '<collision><mesh filename="软件模型.STL"/></collision></link></robot>',encoding='utf-8')
    result=_robot_dependency_assets(tmp_path)
    assert result['asset_sha256']=={str(file.resolve()):digest(file) for file in (urdf,mesh)}
    mesh.unlink()
    with pytest.raises(FileNotFoundError):
        _robot_dependency_assets(tmp_path)


def test_delivery_source_list_includes_actual_model_authority_without_mesh_bytes():
    files=_delivery_sources(ROOT)
    for name in ('__init__.py','robot_model_spec_v5.py','angle_convention.py','whole_body_verifier_v5.py'):
        assert files['model_test/'+name]==digest(ROOT/'model_test'/name)
    assert not any(name.endswith(('.STL','.urdf')) for name in files)


def test_actual_workspace_and_existing_hint16_snapshot_have_complete_asset_indexes():
    from model_test.robot_model_spec_v5 import _urdf_mesh_paths

    snapshot=ROOT/'artifacts/ffgd/v2/diagnostics/hint16/source'
    if not snapshot.is_dir():
        pytest.skip('The completed local frozen Hint16 snapshot is unavailable')
    records=[]
    for root in (ROOT,snapshot):
        index=_robot_dependency_assets(root)
        urdf=Path(index['urdf'])
        expected={str(path.resolve()) for path in (urdf,*_urdf_mesh_paths(urdf).values())}
        assert set(index['asset_sha256'])==expected
        assert len(expected)>1
        records.append({Path(path).relative_to(root).as_posix():value for path,value in index['asset_sha256'].items()})
    assert records[0]==records[1]
