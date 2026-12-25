import multiprocessing as mp
import os
from contextlib import contextmanager


class Road:
    def __init__(self, make_episode):
        self.make_episode = make_episode
        self.episode = make_episode()
        self.observation = self.episode.observation()

    def step(self, action):
        observation, reward, terminated, truncated = self.episode.step(action)
        final = observation if truncated else None
        metrics = None
        if terminated or truncated:
            metrics = self.episode.metrics()
            self.episode = self.make_episode()
            observation = self.episode.observation()
        self.observation = observation
        return observation, reward, terminated, truncated, final, metrics


class SingleRoad:
    def __init__(self, make_episode):
        self.road = Road(make_episode)

    @property
    def observations(self):
        return [self.road.observation]

    def step(self, actions):
        return [self.road.step(actions[0])]


def make_roadies_episode():
    from main import DrivingEpisode, TrafficSimulation, generate_seed

    return DrivingEpisode(TrafficSimulation(generate_seed()))


def _simulate(pipe):
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

    with pipe:
        road = Road(make_roadies_episode)
        pipe.send(road.observation)
        while (action := pipe.recv()) is not None:
            pipe.send(road.step(action))


class ParallelRoads:
    def __init__(self, pipes):
        self.pipes = pipes
        self.observations = [pipe.recv() for pipe in pipes]

    def step(self, actions):
        for pipe, action in zip(self.pipes, actions, strict=True):
            pipe.send(action)
        results = [pipe.recv() for pipe in self.pipes]
        self.observations = [result[0] for result in results]
        return results


@contextmanager
def parallel_roads(count):
    context = mp.get_context("spawn")
    workers = []
    try:
        for _ in range(count):
            parent, child = context.Pipe()
            worker = context.Process(target=_simulate, args=(child,), daemon=True)
            worker.start()
            child.close()
            workers.append((parent, worker))
        yield ParallelRoads([pipe for pipe, _ in workers])
    finally:
        for pipe, worker in workers:
            try:
                pipe.send(None)
            except OSError:
                pass
            pipe.close()
        for _, worker in workers:
            worker.join(timeout=3)
            if worker.is_alive():
                worker.terminate()
                worker.join()
            worker.close()
