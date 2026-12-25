import pygame
import random

from vehicles.vehicle import Vehicle


class Thar(Vehicle):
    def __init__(self, x, y, seed=None):
        super().__init__()

        rng = random.Random(seed)

        self.speed_factor = rng.uniform(0.0, 1.0)
        self.steering_factor = rng.uniform(0.0, 1.0)

        self.position = pygame.Vector2(x, y)
        self.velocity = pygame.Vector2(0, 0)
        self.acceleration = pygame.Vector2(0, 0)

        self.width = 45
        self.height = 80
        self.mass = 1850

        self.max_speed = 140 + self.speed_factor * 120
        self.acceleration_rate = 65 + self.speed_factor * 65

        self.turn_rate = 40 + self.steering_factor * 75
        self.max_steering_angle = 15 + self.steering_factor * 15

        self.drag = 0.6
        self.brake_strength = 2.5

        self.angle = 0

        self.set_sprite("thar/thar.png")
