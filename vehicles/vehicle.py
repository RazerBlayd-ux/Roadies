from functools import cached_property, lru_cache
from pathlib import Path

import pygame


ASSETS = Path(__file__).resolve().parent.parent / "assets"


@lru_cache(maxsize=16)
def load_sprite(path, width, height, trim=True):
    sprite = pygame.image.load(str(ASSETS / path)).convert_alpha()
    if trim:
        sprite = sprite.subsurface(sprite.get_bounding_rect(min_alpha=128)).copy()
    return pygame.transform.smoothscale(sprite, (width, height))


@lru_cache(maxsize=32)
def resized_sprite(path, size, trim, target, player):
    image = load_sprite(path, *size, trim)
    if size != target:
        image = pygame.transform.smoothscale(image, target)
    if player:
        image = image.copy()
        for x in range(target[0]):
            for y in range(target[1]):
                r, g, b, a = image.get_at((x, y))
                if r > g * 1.4 and r > b * 1.4:
                    image.set_at((x, y), (g, int(0.77 * r), min(255, r + 32), a))
    return image


class Vehicle:
    def __init__(self):
        self.position = None
        self.velocity = None
        self.acceleration = None

        self.width = None
        self.height = None
        self.mass = None

        self.max_speed = None
        self.acceleration_rate = None
        self.turn_rate = None
        self.max_steering_angle = None
        self.drag = None
        self.brake_strength = None

        self.angle = 0

        self.player_paint = False

    def set_sprite(self, path, trim=True):
        self.sprite_source = path, (self.width, self.height), trim
        self.__dict__.pop("sprite", None)

    @cached_property
    def sprite(self):
        if not hasattr(self, "sprite_source"):
            return None
        return resized_sprite(*self.sprite_source, (self.width, self.height), self.player_paint).copy()

    def update(self, throttle, steering, brake, dt):
        forward = pygame.Vector2(0, -1).rotate(self.angle)

        self.acceleration = (
            forward * throttle * self.acceleration_rate
        )

        self.velocity += self.acceleration * dt

        if brake > 0:
            self.velocity *= max(
                0,
                1 - self.brake_strength * brake * dt
            )

        self.velocity *= max(0, 1 - self.drag * dt)

        speed_squared = self.velocity.length_squared()
        if speed_squared > self.max_speed ** 2:
            speed_squared = self.max_speed ** 2
            self.velocity.scale_to_length(self.max_speed)

        self.position += self.velocity * dt

        if speed_squared > 1:
            self.angle += steering * self.turn_rate * dt

    def draw(self, screen):
        rotated_sprite = pygame.transform.rotate(
            self.sprite,
            -self.angle
        )

        rect = rotated_sprite.get_rect(
            center=(self.position.x, self.position.y)
        )

        screen.blit(rotated_sprite, rect)
