"""Offline validation; run from anywhere with Python 3.10+ and a C compiler."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ocean" / "nmmo3"))
from strategy_context import StrategyContext, CHANNELS
from strategy_prompt import build_messages
from reward_shaping import parse_guidance

with tempfile.TemporaryDirectory() as d:
    for name in ("test_action_guidance", "test_population_context"):
        exe = str(Path(d) / name)
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", str(ROOT / "tests" / (name + ".c")), "-lm", "-o", exe], check=True)
        raw = subprocess.check_output([exe], cwd=ROOT, text=True)
        if name == "test_population_context":
            data = json.loads(raw)
            context = StrategyContext(**data)
            expected = [-1, 5, 3, 4, 5, 6, 7, 8, 9]
            for key, value in zip(CHANNELS, expected):
                assert math.isclose(context.recent_events[key], value / 30, abs_tol=1e-8)
            assert math.isclose(context.mean_equipment_attack, 50/3, abs_tol=1e-6)
            assert context.exploration_coverage == .25
            assert math.isclose(context.recent_base_return, 34/30, abs_tol=1e-8)
            assert context.current_objective is None
            assert json.loads(context.to_json())["num_agents"] == 3
            assert "population" in build_messages(context)[0]["content"]
            result = parse_guidance(json.dumps({"objective":"explore", "reward_preferences":{k:.5 for k in CHANNELS}, "horizon":50}))
            assert result.horizon == 50 and result.preferences["pioneer"] == .5
        print(name + ": PASS")
print("All offline population tests passed.")
