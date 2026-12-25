import pygame
import random

from vehicles.vehicle import Vehicle


class Bike(Vehicle):
    BIKE_TYPES = [
        "bike",
        "ktm",
        "harley",
        "splendor"
    ]

    def __init__(self, x, y, seed=None):
        super().__init__()

        rng = random.Random(seed)

        self.speed_factor = rng.uniform(0.0, 1.0)
        self.steering_factor = rng.uniform(0.0, 1.0)

        visual_rng = random.Random(
            f"bike-{seed}" if seed is not None else None
        )

        self.bike_type = visual_rng.choice(
            self.BIKE_TYPES
        )

        self.position = pygame.Vector2(x, y)
        self.velocity = pygame.Vector2(0, 0)
        self.acceleration = pygame.Vector2(0, 0)

        self.width = 22
        self.height = 48
        self.mass = 220

        self.max_speed = 160 + self.speed_factor * 160

        self.acceleration_rate = (
            100 + self.speed_factor * 100
        )

        self.turn_rate = (
            90 + self.steering_factor * 120
        )

        self.max_steering_angle = (
            25 + self.steering_factor * 20
        )

        self.drag = 0.4
        self.brake_strength = 4

        self.angle = 0

        self.set_sprite(f"bikes/{self.bike_type}.png")
