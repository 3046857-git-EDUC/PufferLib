"""Offline provider using the production Python bridge, prompt and response parser."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocean" / "nmmo3"))
from strategy_cli import run_strategy_cli
from strategy_context import CHANNELS
from strategy_prompt import build_messages

def request(context):
    assert context.num_agents == 3 and context.num_environments == 2
    assert context.agent_steps == 3 and context.exploration_coverage == .25
    assert context.recent_events["pioneer"] == 1
    assert set(context.recent_events) == set(CHANNELS)
    assert "population" in build_messages(context)[0]["content"]
    return json.dumps({"objective":"explore", "reward_preferences":{k: .75 for k in CHANNELS},
                       "horizon":3}), 42, 25

if __name__ == "__main__":
    run_strategy_cli(request)
