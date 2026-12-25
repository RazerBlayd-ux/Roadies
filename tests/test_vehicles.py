import os

import pygame
import pytest

from vehicles.auto import Auto
from vehicles.bike import Bike
from vehicles.car import Car
from vehicles.thar import Thar
from vehicles.truck import Truck


DT = 1 / 60
CASES = (
    ("Green car", Car, ("green",), 42),
    ("Yellow car", Car, ("yellow",), 42),
    ("Red car", Car, ("red",), 42),
    ("Bike", Bike, (), 1),
    ("KTM", Bike, (), 9),
    ("Harley", Bike, (), 2),
    ("Splendor", Bike, (), 0),
    ("Truck", Truck, (), 42),
    ("Thar", Thar, (), 42),
    ("Auto", Auto, (), 42),
)


def make_vehicle(index, x=150, y=150):
    _, vehicle_type, args, seed = CASES[index]
    return vehicle_type(x, y, *args, seed=seed)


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


@pytest.fixture(params=range(len(CASES)), ids=[case[0] for case in CASES])
def vehicle(request):
    return make_vehicle(request.param)


def test_initial_state_and_drawing(vehicle):
    assert vehicle.position == (150, 150)
    assert vehicle.velocity.length() == 0
    assert vehicle.angle == 0
    assert vehicle.sprite.get_size() == (vehicle.width, vehicle.height)
    for angle in (0, 45, 90):
        canvas = pygame.Surface((300, 300), pygame.SRCALPHA)
        vehicle.angle = angle
        vehicle.draw(canvas)
        bounds = canvas.get_bounding_rect(min_alpha=128)
        assert bounds.width > 0 and bounds.height > 0
        assert bounds.collidepoint(vehicle.position)
        if angle == 90:
            assert bounds.width > bounds.height


def test_acceleration_and_motion(vehicle):
    vehicle.update(throttle=1, steering=0, brake=0, dt=DT)
    expected_speed = vehicle.acceleration_rate * DT * (1 - vehicle.drag * DT)
    assert vehicle.velocity.y == pytest.approx(-expected_speed)
    assert vehicle.position.y == pytest.approx(150 - expected_speed * DT)
    assert vehicle.position.x == 150


def test_braking_slows_more_than_coasting(vehicle):
    vehicle.velocity.update(0, -50)
    vehicle.update(0, 0, 0, DT)
    coasting = vehicle.velocity.length()
    vehicle.velocity.update(0, -50)
    vehicle.update(0, 0, 1, DT)
    assert 0 < vehicle.velocity.length() < coasting < 50


def test_speed_limit(vehicle):
    vehicle.velocity.update(0, -2 * vehicle.max_speed)
    vehicle.update(1, 0, 0, DT)
    assert vehicle.velocity.length() == pytest.approx(vehicle.max_speed)


def test_steering(vehicle):
    vehicle.update(0, 1, 0, DT)
    assert vehicle.angle == 0
    vehicle.velocity.update(0, -50)
    vehicle.update(0, 1, 0, DT)
    assert vehicle.angle == pytest.approx(vehicle.turn_rate * DT)
    vehicle.update(0, -1, 0, DT)
    assert vehicle.angle == pytest.approx(0)


def test_variants_and_seeded_behavior():
    fleet = [make_vehicle(i) for i in range(len(CASES))]
    assert {v.car_type for v in fleet if isinstance(v, Car)} == set(Car.PERSONALITIES)
    assert {v.bike_type for v in fleet if isinstance(v, Bike)} == set(Bike.BIKE_TYPES)
    for index, first in enumerate(fleet):
        second = make_vehicle(index)
        assert first.max_speed == second.max_speed
        assert first.turn_rate == second.turn_rate
        assert first.sprite is not second.sprite


def drive():
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode((1000, 640))
        pygame.display.set_caption("Roadies | Vehicle test")
        clock = pygame.time.Clock()
        font = pygame.font.SysFont("Segoe UI", 16)
        title = pygame.font.SysFont("Segoe UI", 21, bold=True)
        pad = pygame.Rect(0, 100, 1000, 490)
        index = 0
        vehicle = make_vehicle(index, *pad.center)
        while True:
            clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return
                if pygame.K_0 <= event.key <= pygame.K_9:
                    index = (event.key - pygame.K_1) % 10
                elif event.key == pygame.K_TAB:
                    index = (index + 1) % len(CASES)
                elif event.key != pygame.K_r:
                    continue
                vehicle = make_vehicle(index, *pad.center)

            keys = pygame.key.get_pressed()
            throttle = keys[pygame.K_w] or keys[pygame.K_UP]
            brake = keys[pygame.K_s] or keys[pygame.K_DOWN] or keys[pygame.K_SPACE]
            left = keys[pygame.K_a] or keys[pygame.K_LEFT]
            right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
            vehicle.update(throttle, right - left, brake, DT)
            pos = vehicle.position
            pos.x = pad.left + (pos.x - pad.left) % pad.width
            pos.y = pad.top + (pos.y - pad.top) % pad.height

            screen.fill("#111D25")
            pygame.draw.rect(screen, "#303F48", pad)
            for x in range(0, pad.width, 50):
                pygame.draw.line(screen, "#3A4A53", (x, pad.top), (x, pad.bottom - 1))
            for y in range(pad.top, pad.bottom, 50):
                pygame.draw.line(screen, "#3A4A53", (0, y), (pad.right, y))
            screen.set_clip(pad)
            vehicle.draw(screen)
            screen.set_clip(None)

            screen.blit(title.render(CASES[index][0], True, "#53EFC4"), (18, 12))
            stats = (f"Speed  {vehicle.velocity.length():.1f} / {vehicle.max_speed:.1f} px/s"
                     f"       Heading  {vehicle.angle % 360:.0f}°       Turn rate  {vehicle.turn_rate:.1f}°/s")
            screen.blit(font.render(stats, True, "white"), (355, 17))
            for i, (name, *_) in enumerate(CASES):
                color = "#53EFC4" if i == index else "#C9D9DF"
                screen.blit(font.render(f"{(i + 1) % 10}  {name}", True, color), (11 + i * 100, 60))
            help_text = "W / ↑  Accelerate     A D / ← →  Steer     S / ↓ / Space  Brake     Tab  Next vehicle     R  Reset     Esc  Exit"
            screen.blit(font.render(help_text, True, "white"), (22, 604))
            pygame.display.flip()
    finally:
        pygame.quit()


if __name__ == "__main__":
    drive()
