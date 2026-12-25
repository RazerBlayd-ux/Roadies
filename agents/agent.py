from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


STATE_DIM = 100
ACTION_DIM = 9
LEARNING_RATE = 0.003
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPSILON = 0.2
VAL_COEF = 0.5
ROLLOUT_SIZE = 2048
BATCH_SIZE = 64
EPOCHS = 10
MAX_GRAD_NORM = 0.5
ENTROPY_COEF = 0.01

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("training_cycles", torch.zeros((), dtype=torch.long))
        self.shared = nn.Sequential(
            nn.Linear(STATE_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.actor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, ACTION_DIM),
        )
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, state):
        features = self.shared(state)
        return self.actor(features), self.critic(features)

    def distribution(self, states):
        logits, values = self(states)
        return Categorical(logits=logits), values.squeeze(-1)

    @torch.no_grad()
    def select_action(self, state):
        dist, value = self.distribution(state)
        action = dist.sample()
        return action, dist.log_prob(action), value

    @torch.inference_mode()
    def drive(self, observation):
        state = torch.as_tensor(observation, dtype=torch.float32, device=next(self.parameters()).device)
        logits = self.actor(self.shared(state))
        dist = Categorical(logits=logits, validate_args=False)
        return dist.sample().item(), dist.probs.tolist()

    def evaluate_actions(self, states, actions):
        dist, values = self.distribution(states)
        if actions.shape == (*dist.batch_shape, 1):
            actions = actions.squeeze(-1)
        if actions.shape != dist.batch_shape:
            raise ValueError("Expected one action per state")
        return dist.log_prob(actions), values, dist.entropy()

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        weights.setdefault("training_cycles", torch.zeros((), dtype=torch.long))
        self.load_state_dict(weights)


class RolloutBuffer:
    def __init__(self, capacity=ROLLOUT_SIZE, device=DEVICE, num_roads=1):
        if capacity < 1:
            raise ValueError("Rollout capacity must be positive")
        if num_roads < 1 or capacity % num_roads:
            raise ValueError("Rollout capacity must be divisible by the number of roads")
        self.num_roads = num_roads
        self.capacity = capacity
        self.pos = 0
        self.states = torch.zeros(capacity, STATE_DIM, device=device)
        self.actions = torch.zeros(capacity, dtype=torch.long, device=device)
        self.log_probs = torch.zeros(capacity, device=device)
        self.rewards = torch.zeros(capacity, device=device)
        self.values = torch.zeros(capacity, device=device)
        self.next_values = torch.zeros(capacity, device=device)
        self.terminated = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.truncated = torch.zeros(capacity, dtype=torch.bool, device=device)

    def __len__(self):
        return self.pos

    def is_full(self):
        return self.pos >= self.capacity

    def clear(self):
        self.pos = 0

    @torch.no_grad()
    def add(self, state, action, log_prob, reward, value, next_value, terminated, truncated):
        if self.is_full():
            raise RuntimeError("Rollout buffer is full")
        i = self.pos
        self.states[i] = state.reshape(STATE_DIM)
        self.actions[i] = action
        self.log_probs[i] = log_prob
        self.rewards[i] = reward
        self.values[i] = value
        self.next_values[i] = 0.0 if terminated else next_value
        self.terminated[i] = terminated
        self.truncated[i] = truncated
        self.pos += 1

    @torch.no_grad()
    def compute_gae(self):
        n = self.pos
        deltas = self.rewards[:n] + GAMMA * self.next_values[:n] - self.values[:n]
        continuing = ~(self.terminated[:n] | self.truncated[:n])
        deltas = deltas.view(-1, self.num_roads)
        continuing = continuing.view_as(deltas)
        advantages = deltas.cpu()
        scan = advantages.numpy()
        discounts = (GAMMA * GAE_LAMBDA * continuing).cpu().numpy()
        for i in range(len(scan) - 2, -1, -1):
            scan[i] += discounts[i] * scan[i + 1]
        advantages = advantages.flatten().to(deltas.device)
        returns = advantages + self.values[:n]
        return advantages, returns


class PPOTrainer:
    def __init__(self, model, make_episode=None, rollout_size=ROLLOUT_SIZE, *, roads=None):
        from agents.roads import SingleRoad

        if (make_episode is None) == (roads is None):
            raise ValueError("Supply one episode factory or one group of roads")
        self.roads = SingleRoad(make_episode) if roads is None else roads
        self.model = model
        self.device = next(model.parameters()).device
        self.optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        self.buffer = RolloutBuffer(rollout_size, self.device, len(self.roads.observations))
        self.finished_episodes = []

    def state_tensor(self, observation):
        return torch.as_tensor(observation, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def collect_rollout(self):
        buffer = self.buffer
        buffer.clear()
        self.finished_episodes.clear()
        count = buffer.num_roads
        timeouts = {}
        rewards, terminated_flags, truncated_flags = [], [], []
        while not buffer.is_full():
            states = self.state_tensor(self.roads.observations)
            actions, log_probs, values = self.model.select_action(states)
            results = self.roads.step(actions.tolist())
            batch = slice(buffer.pos, buffer.pos + count)
            buffer.states[batch] = states
            buffer.actions[batch] = actions
            buffer.log_probs[batch] = log_probs
            buffer.values[batch] = values
            for i, (_, reward, terminated, truncated, final, metrics) in enumerate(results):
                if metrics is not None:
                    self.finished_episodes.append({"road": i + 1, **metrics})
                if truncated:
                    timeouts[buffer.pos + i] = final
                rewards.append(reward)
                terminated_flags.append(terminated)
                truncated_flags.append(truncated)
            buffer.pos += count

        buffer.rewards.copy_(torch.as_tensor(rewards, dtype=buffer.rewards.dtype))
        buffer.terminated.copy_(torch.as_tensor(terminated_flags))
        buffer.truncated.copy_(torch.as_tensor(truncated_flags))

        buffer.next_values[:-count] = buffer.values[count:]
        last_states = self.state_tensor(self.roads.observations)
        buffer.next_values[-count:] = self.model(last_states)[1].squeeze(-1)
        if timeouts:
            final_states = self.state_tensor(list(timeouts.values()))
            buffer.next_values[list(timeouts)] = self.model(final_states)[1].squeeze(-1)
        buffer.next_values.masked_fill_(buffer.terminated, 0.0)

    def loss(self, indices, advantages, returns):
        buffer = self.buffer
        log_probs, values, entropy = self.model.evaluate_actions(
            buffer.states[indices], buffer.actions[indices]
        )
        ratio = (log_probs - buffer.log_probs[indices]).exp()
        clipped = ratio.clamp(1 - CLIP_EPSILON, 1 + CLIP_EPSILON)
        adv = advantages[indices]
        policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
        value_loss = nn.functional.mse_loss(values, returns[indices])
        return policy_loss + VAL_COEF * value_loss - ENTROPY_COEF * entropy.mean()

    def update(self):
        if not self.buffer.is_full():
            raise RuntimeError("Collect a full rollout before updating")
        advantages, returns = self.buffer.compute_gae()
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        for _ in range(EPOCHS):
            order = torch.randperm(len(self.buffer), device=self.device)
            for indices in order.split(BATCH_SIZE):
                loss = self.loss(indices, advantages, returns)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), MAX_GRAD_NORM)
                self.optimizer.step()
        self.buffer.clear()
        self.model.training_cycles.add_(1)

    def train(self, rollouts, output_path=None, *, snapshots=None):
        from time import perf_counter
        from agents.performance import PerformanceReport

        report = PerformanceReport(output_path, "Training") if output_path is not None else None
        self.model.train()
        for i in range(rollouts):
            started = perf_counter()
            self.collect_rollout()
            average_reward = self.buffer.rewards.mean()
            self.update()
            reward = average_reward.item()
            rate = self.buffer.capacity / (perf_counter() - started)
            cycle = self.model.training_cycles.item()
            if snapshots and cycle in snapshots:
                self.model.save(snapshots[cycle])
                print(f"Saved checkpoint {snapshots[cycle]}", flush=True)
            if report is not None:
                self.model.save(output_path)
                report.record(cycle, self.finished_episodes)
            print(f"Cycle {cycle} | {i + 1}/{rollouts} this run | "
                  f"{rate:.0f} decisions/s | mean reward {reward:+.3f}", flush=True)


@contextmanager
def roadies_trainer(*, device=DEVICE, fast=False, checkpoint=None):
    from agents.roads import make_roadies_episode, parallel_roads

    model = ActorCritic().to(device)
    if checkpoint:
        model.load(checkpoint)

    if fast:
        with parallel_roads(4) as roads:
            yield PPOTrainer(model, roads=roads)
    else:
        yield PPOTrainer(model, make_roadies_episode)


def train_roadies(rollouts, output_path, *, device=DEVICE, fast=False, checkpoint=None):
    if rollouts <= 0:
        raise ValueError("Choose a positive number of rollouts")
    with roadies_trainer(device=device, fast=fast, checkpoint=checkpoint) as trainer:
        trainer.train(rollouts, output_path)


if __name__ == "__main__":
    model = ActorCritic().to(DEVICE)
    states = torch.randn(BATCH_SIZE, STATE_DIM, device=DEVICE)
    actions, old_log_probs, old_values = model.select_action(states)
    log_probs, values, entropy = model.evaluate_actions(states, actions)
    torch.testing.assert_close(log_probs, old_log_probs)
    torch.testing.assert_close(values, old_values)
    assert actions.shape == log_probs.shape == values.shape == entropy.shape == (BATCH_SIZE,)
    assert not old_log_probs.requires_grad and not old_values.requires_grad
    assert log_probs.requires_grad and values.requires_grad and entropy.requires_grad
    print("Action evaluation checks passed.")
    action, probabilities = model.drive(states[0])
    print("Sampled action:", action)
    print("Action probabilities:", probabilities)
