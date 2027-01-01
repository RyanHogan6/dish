"""DishBrain-style Pong on the simulated dish.

Kagan et al. 2022 encoded ball position on 8 sensory electrodes and moved a
paddle from motor-region activity. This module keeps that closed loop on the
Izhikevich sheet. There are no living cells and no new dataset. The published
comparison is average rally length against a random-paddle control.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.network import SimulatedDish, build_network


def _pong(config: dict[str, Any]) -> dict[str, Any]:
    return config["kagan_pong"]


def sensory_rates(ball_x: float, ball_y: float, n_pads: int, sensory_pads: list[int]) -> np.ndarray:
    """Place-code ball y on 8 pads and rate-code ball x from 4-40 Hz."""
    rates = np.zeros(n_pads, dtype=np.float32)
    y = float(np.clip(ball_y, 0.0, 1.0))
    x = float(np.clip(ball_x, 0.0, 1.0))
    rate_hz = 4.0 + 36.0 * x
    intensity = float(np.clip(rate_hz / 40.0, 0.0, 1.0))
    centers = np.linspace(0.0, 1.0, len(sensory_pads))
    weights = np.exp(-0.5 * ((centers - y) / 0.18) ** 2)
    weights = weights / max(float(weights.max()), 1e-6)
    for pad, weight in zip(sensory_pads, weights, strict=True):
        rates[int(pad)] = np.float32(intensity * float(weight))
    return rates


def motor_counts(spikes: np.ndarray, positions: np.ndarray) -> tuple[int, int]:
    """Top half of the sheet moves the paddle up; bottom half moves it down."""
    fired = np.asarray(spikes).reshape(-1).astype(bool)
    up = int(np.count_nonzero(fired & (positions[:, 1] >= 0.5)))
    down = int(np.count_nonzero(fired & (positions[:, 1] < 0.5)))
    return up, down


def paddle_step(paddle_y: float, up: float, down: float, speed: float) -> float:
    delta = 0.0
    if up > down:
        delta = speed
    elif down > up:
        delta = -speed
    return float(np.clip(paddle_y + delta, 0.0, 1.0))


class PongGame:
    def __init__(self, config: dict[str, Any], seed: int) -> None:
        pong = _pong(config)
        self.rng = np.random.default_rng(seed)
        self.paddle_height = float(pong["paddle_height"])
        self.ball_speed = float(pong["ball_speed"])
        self.paddle_speed = float(pong["paddle_speed"])
        self.reset_serve()

    def reset_serve(self) -> None:
        self.ball_x = 0.85
        self.ball_y = float(self.rng.uniform(0.2, 0.8))
        angle = float(self.rng.uniform(-0.6, 0.6))
        self.vel_x = -self.ball_speed
        self.vel_y = self.ball_speed * angle
        self.paddle_y = 0.5
        self.hits = 0

    def advance_ball(self) -> str | None:
        self.ball_x += self.vel_x
        self.ball_y += self.vel_y
        if self.ball_y <= 0.0 or self.ball_y >= 1.0:
            self.vel_y *= -1.0
            self.ball_y = float(np.clip(self.ball_y, 0.0, 1.0))
        if self.ball_x >= 1.0:
            self.vel_x *= -1.0
            self.ball_x = 1.0
        if self.ball_x <= 0.08:
            paddle_top = self.paddle_y + self.paddle_height / 2.0
            paddle_bot = self.paddle_y - self.paddle_height / 2.0
            if paddle_bot <= self.ball_y <= paddle_top:
                self.vel_x = abs(self.vel_x)
                self.ball_x = 0.08
                self.hits += 1
                return "hit"
            rally = self.hits
            self.reset_serve()
            return "miss" if rally == 0 else "end"
        return None


def _feedback_rates(
    event: str | None,
    n_pads: int,
    sensory_pads: list[int],
    rng: np.random.Generator,
) -> np.ndarray | None:
    if event == "hit":
        rates = np.zeros(n_pads, dtype=np.float32)
        for pad in sensory_pads:
            rates[int(pad)] = 1.0
        return rates
    if event in {"miss", "end"}:
        rates = np.zeros(n_pads, dtype=np.float32)
        chosen = rng.choice(sensory_pads, size=max(1, len(sensory_pads) // 2), replace=False)
        rates[chosen] = rng.uniform(0.4, 1.0, size=chosen.shape[0]).astype(np.float32)
        return rates
    return None


def play_session(
    config: dict[str, Any],
    *,
    controller: str,
    recurrent: bool,
    seed: int,
) -> dict[str, Any]:
    """Play one session and return rally statistics."""
    if controller not in {"dish", "random"}:
        raise ValueError(f"Unknown controller {controller}")
    pong = _pong(config)
    dish_cfg = dict(config)
    dish_cfg["dish"] = dict(config["dish"])
    dish_cfg["dish"]["recurrent"] = bool(recurrent)
    dish_cfg["seed"] = int(seed)
    dish_cfg["noise_seed"] = int(pong["noise_seed"])
    dish: SimulatedDish | None = None
    if controller == "dish":
        dish = build_network(dish_cfg)
        dish.begin_session(1)
    game = PongGame(config, seed=seed)
    rng = np.random.default_rng(seed + 17)
    sensory = [int(p) for p in pong["sensory_pads"]]
    n_pads = int(config["dish"]["n_pads"])
    steps = int(pong["session_steps"])
    dish_steps = int(pong["dish_steps_per_tick"])
    t1_steps = int(pong["t1_steps"])
    rallies: list[int] = []
    aces = 0
    long_rallies = 0
    t1_rallies: list[int] = []
    t2_rallies: list[int] = []
    current_hits = 0

    for tick in range(steps):
        if controller == "dish":
            assert dish is not None
            rates = sensory_rates(game.ball_x, game.ball_y, n_pads, sensory)
            spikes = None
            for _ in range(dish_steps):
                spikes = dish.step_pads(rates[None, :])
            up, down = motor_counts(spikes[0], dish.positions)
            game.paddle_y = paddle_step(game.paddle_y, up, down, game.paddle_speed)
        else:
            move = float(rng.choice([-1.0, 0.0, 1.0]))
            game.paddle_y = float(
                np.clip(game.paddle_y + move * game.paddle_speed, 0.0, 1.0)
            )
        event = game.advance_ball()
        if event == "hit":
            current_hits += 1
        elif event in {"miss", "end"}:
            rallies.append(current_hits)
            if current_hits == 0:
                aces += 1
            if current_hits > 3:
                long_rallies += 1
            if tick < t1_steps:
                t1_rallies.append(current_hits)
            else:
                t2_rallies.append(current_hits)
            current_hits = 0
        if controller == "dish" and event is not None:
            feedback = _feedback_rates(event, n_pads, sensory, rng)
            if feedback is not None:
                assert dish is not None
                for _ in range(int(pong["feedback_steps"])):
                    dish.step_pads(feedback[None, :])

    if current_hits:
        rallies.append(current_hits)
        if tick >= t1_steps:
            t2_rallies.append(current_hits)
        else:
            t1_rallies.append(current_hits)

    def _mean(values: list[int]) -> float:
        return float(np.mean(values)) if values else 0.0

    return {
        "controller": controller,
        "recurrent": bool(recurrent) if controller == "dish" else False,
        "n_rallies": len(rallies),
        "mean_rally_length": _mean(rallies),
        "aces": aces,
        "long_rallies": long_rallies,
        "t1_mean_rally_length": _mean(t1_rallies),
        "t2_mean_rally_length": _mean(t2_rallies),
        "session_steps": steps,
        "living_cells": False,
    }


def run_kagan_comparison(config: dict[str, Any]) -> dict[str, Any]:
    pong = _pong(config)
    seed = int(config["seed"])
    dish_on = play_session(config, controller="dish", recurrent=True, seed=seed)
    dish_off = play_session(config, controller="dish", recurrent=False, seed=seed)
    random_ctrl = play_session(config, controller="random", recurrent=False, seed=seed)
    return {
        "status": "scored_simulated_pong",
        "living_cells": False,
        "dataset": None,
        "metric": "mean_rally_length",
        "scale_1.00": dish_on,
        "connections_off": dish_off,
        "random_paddle": random_ctrl,
        "dish_minus_random": float(
            dish_on["mean_rally_length"] - random_ctrl["mean_rally_length"]
        ),
        "published_note": (
            "Kagan et al. 2022 reported that living cultures increased rally "
            "length from the first 5 min to the last 15 min, while the random "
            "in-silico paddle did not. This run is a simulated sheet only."
        ),
        "sensory_pads": list(pong["sensory_pads"]),
    }
