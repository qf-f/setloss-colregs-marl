import ast
from pathlib import Path

import pytest

from egmappo.env.colregs import EncounterType, Obligation
from egmappo.eval.metrics import EncounterGeometry, compliance_geometric


def test_metrics_module_has_no_rule_module_dependency():
    source = Path("egmappo/eval/metrics.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert all("expert" not in name.lower() for name in imported)
    assert "egmappo.expert" not in source


def test_safe_crossing_from_stern_is_compliant_without_action_labels():
    geometry = [EncounterGeometry("agent_0", "agent_1", EncounterType.CROSSING, Obligation.GIVE_WAY)]
    trajectory = {
        "agent_0": [(0.0, -20.0), (0.0, -10.0), (0.0, -5.0)],
        "agent_1": [(-20.0, 0.0), (-10.0, 0.0), (0.0, 0.0)],
    }
    assert compliance_geometric(trajectory, geometry, d_safe=2.0) == pytest.approx(1.0)


def test_unsafe_pair_is_not_compliant():
    geometry = [EncounterGeometry("agent_0", "agent_1", EncounterType.HEAD_ON, Obligation.GIVE_WAY)]
    trajectory = {"agent_0": [(0.0, 0.0), (1.0, 0.0)], "agent_1": [(0.0, 0.0), (1.0, 0.0)]}
    assert compliance_geometric(trajectory, geometry, d_safe=2.0) == pytest.approx(0.0)


def test_head_on_wrong_passing_side_is_not_compliant_without_collision():
    geometry = [EncounterGeometry("agent_0", "agent_1", EncounterType.HEAD_ON, Obligation.GIVE_WAY)]
    trajectory = {
        "agent_0": [(-20.0, 0.0), (0.0, 5.0), (20.0, 5.0)],
        "agent_1": [(20.0, 0.0), (0.0, -5.0), (-20.0, -5.0)],
    }
    assert compliance_geometric(trajectory, geometry, d_safe=5.0) == pytest.approx(0.0)


def test_overtaking_requires_safe_completed_pass():
    geometry = [EncounterGeometry("agent_0", "agent_1", EncounterType.OVERTAKING, Obligation.GIVE_WAY)]
    trajectory = {
        "agent_0": [(-20.0, 0.0), (-5.0, 0.0), (10.0, 0.0)],
        "agent_1": [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)],
    }
    assert compliance_geometric(trajectory, geometry, d_safe=2.0) == pytest.approx(0.0)
