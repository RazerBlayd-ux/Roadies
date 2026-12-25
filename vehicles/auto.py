import pygame
import random

from vehicles.vehicle import Vehicle


class Auto(Vehicle):
    def __init__(self, x, y, seed=None):
        super().__init__()

        rng = random.Random(seed)

        self.speed_factor = rng.uniform(0.0, 1.0)
        self.steering_factor = rng.uniform(0.0, 1.0)

        self.position = pygame.Vector2(x, y)
        self.velocity = pygame.Vector2(0, 0)
        self.acceleration = pygame.Vector2(0, 0)

        self.width = 32
        self.height = 55
        self.mass = 450

        self.max_speed = 90 + self.speed_factor * 90
        self.acceleration_rate = 60 + self.speed_factor * 60

        self.turn_rate = 75 + self.steering_factor * 105
        self.max_steering_angle = 25 + self.steering_factor * 20

        self.drag = 0.6
        self.brake_strength = 2.8

        self.angle = 0

        self.set_sprite("auto/auto.png")
