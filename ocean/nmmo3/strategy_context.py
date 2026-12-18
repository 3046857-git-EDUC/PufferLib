"""Validated, compact NMMO3 strategic context (no private keys or raw observations)."""
from dataclasses import dataclass, field, asdict
from typing import Mapping
import json
import math

OBJECTIVES = ("survive", "train_combat", "harvest", "equip", "trade", "explore")
CHANNELS = ("death", "pioneer", "combat_level", "profession_level",
            "attack_equipment", "defense_equipment", "tool_equipment",
            "market_purchase", "market_sale")

def finite(value, default=0.0):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError, OverflowError):
        return default

@dataclass
class StrategyContext:
    tick: int
    episode: int = 0
    min_snapshot_tick: int = 0
    num_environments: int = 1
    agent_steps: int = 0
    min_health_fraction: float = 0.0
    low_health_fraction: float = 0.0
    mean_combat_level: float = 0.0
    mean_profession_level: float = 0.0
    mean_equipment_attack: float = 0.0
    mean_equipment_defense: float = 0.0
    mean_gold: float = 0.0
    visited_passable_tiles: int = 0
    passable_tiles: int = 0
    exploration_coverage: float = 0.0
    alive_agents: int = 0
    num_agents: int = 0
    mean_health_fraction: float = 0.0
    nearby_enemy_count: int = 0
    nearby_resource_count: int = 0
    recent_events: dict = field(default_factory=dict)
    recent_base_return: float = 0.0
    current_objective: str | None = None

    def __post_init__(self):
        self.tick = max(0, int(self.tick))
        self.episode = max(0, int(self.episode))
        self.num_agents = max(0, int(self.num_agents))
        self.alive_agents = max(0, min(int(self.alive_agents), self.num_agents))
        self.nearby_enemy_count = max(0, int(self.nearby_enemy_count))
        self.nearby_resource_count = max(0, int(self.nearby_resource_count))
        self.mean_health_fraction = max(0.0, min(1.0, finite(self.mean_health_fraction)))
        for key in ("min_snapshot_tick", "num_environments", "agent_steps",
                    "visited_passable_tiles", "passable_tiles"):
            setattr(self, key, max(0, int(getattr(self, key))))
        self.visited_passable_tiles = min(self.visited_passable_tiles, self.passable_tiles)
        for key in ("min_health_fraction", "low_health_fraction", "exploration_coverage"):
            setattr(self, key, max(0.0, min(1.0, finite(getattr(self, key)))))
        for key in ("mean_combat_level", "mean_profession_level", "mean_equipment_attack",
                    "mean_equipment_defense", "mean_gold"):
            setattr(self, key, max(0.0, finite(getattr(self, key))))
        self.recent_base_return = finite(self.recent_base_return)
        self.current_objective = self.current_objective if self.current_objective in OBJECTIVES else None
        events = self.recent_events if isinstance(self.recent_events, Mapping) else {}
        self.recent_events = {k: finite(events.get(k, 0.0)) for k in CHANNELS}

    def to_json(self):
        return json.dumps(asdict(self), separators=(",", ":"), allow_nan=False)
