from io import BytesIO

import pygame
import pytest
import torch

from agents.agent import (
    ACTION_DIM, GAMMA, GAE_LAMBDA, STATE_DIM, ActorCritic, PPOTrainer, RolloutBuffer,
)
from main import DECISION_STEPS, DT, DrivingEpisode, TrafficSimulation, load_driver


@pytest.fixture(scope="module", autouse=True)
def display():
    with pytest.MonkeyPatch.context() as env:
        env.setenv("SDL_VIDEODRIVER", "dummy")
        pygame.display.init()
        pygame.display.set_mode((1, 1))
        try:
            yield
        finally:
            pygame.display.quit()


def empty_road():
    sim = TrafficSimulation(42)
    sim.vehicles = [sim.player]
    sim.spawn = lambda: None
    return DrivingEpisode(sim)


def test_observation_and_actions():
    episode = DrivingEpisode(TrafficSimulation(7))
    state = torch.tensor(episode.observation())
    assert state.shape == (STATE_DIM,)
    assert torch.isfinite(state).all()
    rows = state[4:].reshape(-1, 8)
    assert rows[:, -1].sum() == len(episode.sim.vehicles) - 1
    assert not any(empty_road().observation()[4:])
    assert len(set((gas, steer) for _, gas, steer in episode.ACTIONS)) == ACTION_DIM


def test_probabilities_and_inference_weights():
    model = load_driver(None)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    episode = DrivingEpisode(TrafficSimulation(42))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    for _ in range(3):
        logits, _ = model(torch.tensor(episode.observation()))
        episode.drive_frame(model)
        selected = episode.action
        probs = torch.tensor(episode.probabilities)
        torch.testing.assert_close(probs, logits.softmax(-1))
        assert probs.sum().item() == pytest.approx(1)
        assert probs[selected] > 0
        for _ in range(DECISION_STEPS - 1):
            episode.drive_frame(model)
            assert episode.action == selected
            torch.testing.assert_close(torch.tensor(episode.probabilities), probs)
    torch.testing.assert_close(before, model.state_dict())
    weights = BytesIO()
    model.save(weights)
    weights.seek(0)
    torch.testing.assert_close(before, load_driver(weights).state_dict())


@pytest.mark.parametrize("batch_size", [1, 64])
def test_action_evaluation(batch_size):
    model = ActorCritic()
    states = torch.randn(batch_size, STATE_DIM)
    actions, old_logs, old_values = model.select_action(states)
    logs, values, entropy = model.evaluate_actions(states, actions[:, None])
    assert logs.shape == values.shape == entropy.shape == (batch_size,)
    torch.testing.assert_close(logs, old_logs)
    torch.testing.assert_close(values, old_values)
    assert not old_logs.requires_grad and not old_values.requires_grad
    assert logs.requires_grad and values.requires_grad and entropy.requires_grad


def test_progress_braking_and_manual_reverse():
    episode = empty_road()
    _, reward, terminated, truncated = episode.step(1)
    assert episode.sim.steps == DECISION_STEPS
    assert reward > 0 and not terminated and not truncated
    episode.step(2)
    assert episode.sim.player.speed == 0
    episode.sim.update(-1, 0)
    assert episode.sim.player.speed < 0


@pytest.mark.parametrize("fraction, expected", [(0.25, 0.3125), (0.5, 0.75), (1.0, 2.0)])
def test_forward_speed_reward(fraction, expected):
    episode = empty_road()
    car = episode.sim.player
    car.speed = fraction * car.vehicle.max_speed
    episode.start_scroll = 0.0
    episode.sim.scroll = car.speed * DT * DECISION_STEPS
    assert episode.reward(0, False) == pytest.approx(expected)

    episode.headway = lambda: (0.4, False)
    assert episode.reward(0, False) == pytest.approx(expected - 1.5 * 0.4)
    car.lane = 2
    assert episode.reward(0, False) == pytest.approx(expected - 1.5 * 0.4 - 0.25)
    episode.oncoming = 2 * episode.DECISIONS_PER_SECOND
    assert episode.reward(0, False) == pytest.approx(expected - 1.5 * 0.4 - 1.25)
    assert episode.reward(0, True) == -25


def test_collision_interrupts_action():
    episode = DrivingEpisode(TrafficSimulation(1))
    sim = episode.sim
    car = sim.player
    other = sim.vehicles[0]
    sim.vehicles = [car, other]
    other.place(car.lane, 0, car.front + other.height + 0.5)
    other.speed = other.cruise = 0
    car.speed = 100
    _, reward, terminated, truncated = episode.step(1)
    assert sim.steps == 1
    assert reward == -25 and terminated and not truncated


def test_idle_and_timeout_are_different():
    episode = empty_road()
    for _ in range(3 * episode.DECISIONS_PER_SECOND):
        _, reward, terminated, truncated = episode.step(0)
    assert reward == -5 and terminated and not truncated
    episode = empty_road()
    episode.decisions = episode.TIME_LIMIT - 1
    _, _, terminated, truncated = episode.step(1)
    assert truncated and not terminated


def test_gae_reset_boundaries_and_buffer_reuse():
    buffer = RolloutBuffer(4, device="cpu")
    state = torch.zeros(1, STATE_DIM)
    for terminated, truncated in [(False, False), (False, True), (True, False), (False, False)]:
        buffer.add(state, torch.tensor([2]), torch.tensor([-1.0]), 1.0,
                   torch.tensor([0.5]), torch.tensor([2.0]), terminated, truncated)
    assert buffer.is_full() and buffer.next_values[2] == 0
    with pytest.raises(RuntimeError):
        buffer.add(state, 0, 0, 0, 0, 0, False, False)
    advantages, returns = buffer.compute_gae()
    delta = 1 + GAMMA * 2 - 0.5
    expected = torch.tensor([delta * (1 + GAMMA * GAE_LAMBDA), delta, 0.5, delta])
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(returns, expected + 0.5)
    buffer.clear()
    assert len(buffer) == 0 and not buffer.is_full()
    buffer.add(state, 0, 0, 1, 0, 0, False, False)
    assert buffer.compute_gae()[0].tolist() == [1.0]


@torch.no_grad()
def test_rollout_and_loss_without_updates():
    model = ActorCritic()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    trainer = PPOTrainer(model, empty_road, rollout_size=8)
    trainer.collect_rollout()
    buffer = trainer.buffer
    assert buffer.is_full()
    logs, values, _ = model.evaluate_actions(buffer.states, buffer.actions)
    torch.testing.assert_close(logs, buffer.log_probs)
    torch.testing.assert_close(values, buffer.values)
    torch.testing.assert_close(buffer.next_values[:-1], values[1:])
    loss = trainer.loss(torch.arange(len(buffer)), *buffer.compute_gae())
    assert torch.isfinite(loss)
    assert not trainer.optimizer.state
    torch.testing.assert_close(before, model.state_dict())


def test_cycle_count_and_legacy_weights():
    model = ActorCritic()
    assert model.training_cycles.item() == 0
    model.training_cycles.fill_(37)
    saved = BytesIO()
    model.save(saved)
    saved.seek(0)
    loaded = load_driver(saved)
    assert loaded.training_cycles.item() == 37
    loaded.drive([0.0] * STATE_DIM)
    assert loaded.training_cycles.item() == 37

    legacy = BytesIO()
    weights = model.state_dict()
    del weights["training_cycles"]
    torch.save(weights, legacy)
    legacy.seek(0)
    loaded.load(legacy)
    assert loaded.training_cycles.item() == 0


def test_parallel_gae_keeps_roads_separate():
    buffer = RolloutBuffer(6, "cpu", num_roads=2)
    state = torch.zeros(STATE_DIM)
    for i, reward in enumerate([1, 10, 2, 20, 3, 30]):
        buffer.add(state, 0, 0, reward, 0, 0, i == 2, i == 3)
    discounts = GAMMA * GAE_LAMBDA
    expected = torch.tensor([1 + discounts * 2, 10 + discounts * 20, 2, 20, 3, 30])
    advantages, returns = buffer.compute_gae()
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(returns, expected)
    with pytest.raises(ValueError):
        RolloutBuffer(7, "cpu", num_roads=2)


@torch.no_grad()
def test_fast_collection_without_updates():
    from agents.roads import parallel_roads

    model = ActorCritic()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with parallel_roads(4) as roads:
        trainer = PPOTrainer(model, roads=roads, rollout_size=16)
        trainer.collect_rollout()
        buffer = trainer.buffer
        assert buffer.is_full() and buffer.num_roads == 4
        assert not (buffer.terminated | buffer.truncated).any()
        torch.testing.assert_close(buffer.next_values[:-4], buffer.values[4:])
        final_values = model(torch.tensor(roads.observations))[1].squeeze(-1)
        torch.testing.assert_close(buffer.next_values[-4:], final_values)
        assert torch.isfinite(trainer.loss(torch.arange(16), *buffer.compute_gae()))
    torch.testing.assert_close(before, model.state_dict())


def test_episode_maxima_and_final_score():
    episode = empty_road()
    episode.TIME_LIMIT = 2
    with pytest.raises(RuntimeError):
        episode.metrics()
    _, first, _, _ = episode.step(1)
    _, last, terminated, truncated = episode.step(2)
    metrics = episode.metrics()
    assert truncated and not terminated
    assert first > 0 and last < 0
    assert metrics["max_reward"] == metrics["max_step_reward"] == first
    assert metrics["end_reward"] == pytest.approx(first + last)
    assert metrics["last_step_reward"] == last
    assert metrics["max_distance_m"] > 0
    assert metrics["max_speed_kmh"] > metrics["mean_speed_kmh"] > 0
    assert metrics["duration_s"] == pytest.approx(2 * DECISION_STEPS * DT)


def test_performance_report_matches_completed_episodes(tmp_path):
    import csv
    import json
    from agents.performance import PerformanceReport

    def short_drive():
        episode = empty_road()
        episode.TIME_LIMIT = 3
        return episode

    trainer = PPOTrainer(ActorCritic(), short_drive, rollout_size=5)
    report = PerformanceReport(tmp_path / "example.pt", "Training")
    for cycle in (1, 2):
        trainer.collect_rollout()
        report.record(cycle, trainer.finished_episodes)
    with report.csv_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["episode"] for row in rows] == ["1", "2", "3"]
    assert [row["cycle"] for row in rows] == ["1", "2", "2"]
    assert all(row["outcome"] == "Time limit" for row in rows)
    html = report.html_path.read_text(encoding="utf-8")
    data = json.loads(html.split('type="application/json">')[1].split("</script>")[0])
    assert data == report.rows
    assert all(float(r["end_reward"]) == d["end_reward"] for r, d in zip(rows, data))
    assert "@@" not in html
    assert trainer.model.training_cycles.item() == 0
    assert not (tmp_path / "example.pt").exists()


def test_simulation_defers_sprite_loading():
    sim = TrafficSimulation(42)
    for _ in range(60):
        sim.update(1, 0)
    assert all("sprite" not in vars(car.vehicle) for car in sim.vehicles)


def test_parallel_advantages_match_recurrence():
    buffer = RolloutBuffer(48, torch.device("cpu"), 4)
    buffer.pos = 48
    buffer.rewards.copy_(torch.linspace(-1, 1, 48))
    buffer.values.copy_(torch.linspace(1, 0, 48))
    buffer.next_values.fill_(0.25)
    buffer.terminated[::7] = True
    buffer.truncated[::11] = True
    expected = buffer.rewards + GAMMA * buffer.next_values - buffer.values
    for i in range(43, -1, -1):
        if not buffer.terminated[i] and not buffer.truncated[i]:
            expected[i] += GAMMA * GAE_LAMBDA * expected[i + 4]
    advantages, returns = buffer.compute_gae()
    assert torch.equal(advantages, expected)
    assert torch.equal(returns, expected + buffer.values)
