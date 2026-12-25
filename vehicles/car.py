import pygame
import random

from vehicles.vehicle import Vehicle


class Car(Vehicle):
    PERSONALITIES = {
        "green": (0.00, 0.33),
        "yellow": (0.34, 0.66),
        "red": (0.67, 1.00)
    }

    def __init__(self, x, y, car_type="green", seed=None):
        super().__init__()

        if car_type not in self.PERSONALITIES:
            raise ValueError(
                "Car type must be 'green', 'yellow' or 'red'"
            )

        self.car_type = car_type

        rng = random.Random(seed)

        lower, upper = self.PERSONALITIES[car_type]

        self.speed_factor = rng.uniform(lower, upper)
        self.steering_factor = rng.uniform(lower, upper)

        self.position = pygame.Vector2(x, y)
        self.velocity = pygame.Vector2(0, 0)
        self.acceleration = pygame.Vector2(0, 0)

        self.width = 40
        self.height = 70
        self.mass = 1200

        self.max_speed = 120 + self.speed_factor * 180
        self.acceleration_rate = 70 + self.speed_factor * 80

        self.turn_rate = 45 + self.steering_factor * 105
        self.max_steering_angle = 15 + self.steering_factor * 20

        self.drag = 0.5
        self.brake_strength = 3

        self.angle = 0

        self.set_sprite(f"cars/{car_type}.png", trim=False)
