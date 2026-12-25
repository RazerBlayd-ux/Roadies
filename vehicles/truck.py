import pygame
import random

from vehicles.vehicle import Vehicle


class Truck(Vehicle):
    def __init__(self, x, y, seed=None):
        super().__init__()

        rng = random.Random(seed)

        self.speed_factor = rng.uniform(0.0, 1.0)
        self.steering_factor = rng.uniform(0.0, 1.0)

        self.position = pygame.Vector2(x, y)
        self.velocity = pygame.Vector2(0, 0)
        self.acceleration = pygame.Vector2(0, 0)

        self.width = 50
        self.height = 135
        self.mass = 10000

        self.max_speed = 80 + self.speed_factor * 100
        self.acceleration_rate = 25 + self.speed_factor * 35

        self.turn_rate = 20 + self.steering_factor * 40
        self.max_steering_angle = 10 + self.steering_factor * 15

        self.drag = 0.7
        self.brake_strength = 1.5

        self.angle = 0

        self.set_sprite("trucks/truck.png")
