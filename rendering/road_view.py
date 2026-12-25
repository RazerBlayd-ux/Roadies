from functools import lru_cache
import math
import random

import pygame


INK = (17, 29, 37)
PAPER = (241, 247, 245)
MUTED = (166, 188, 193)
MINT = (83, 239, 196)
GOLD = (255, 200, 74)
PIXELS_PER_METER = 20


def tree(surface, rng, x, y, radius):
    circle = pygame.draw.circle
    palette = rng.choice((
        ((29, 77, 55), (38, 100, 66), (53, 124, 73), (87, 151, 80)),
        ((39, 83, 48), (58, 108, 52), (80, 135, 61), (117, 159, 70)),
        ((24, 76, 64), (32, 96, 70), (41, 117, 80), (71, 145, 87)),
    ))
    circle(surface, (50, 98, 57), (x + radius // 4, y + radius // 3), radius)
    circle(surface, palette[0], (x, y), radius)
    for i in range(12):
        angle = i * 2.4
        r = radius * (0.71 - 0.05 * i)
        cx = round(x + r * math.cos(angle))
        cy = round(y + r * math.sin(angle))
        size = round(radius * rng.uniform(0.32, 0.49))
        circle(surface, palette[1], (cx, cy), size)
        circle(surface, palette[2], (cx - 2, cy - 3), int(size * 0.84))
        circle(surface, palette[3], (cx - size // 3, cy - size // 2), size // 2)


def landscape(width, left, lane_width, lanes):
    height = 1920
    tile = pygame.Surface((width, height)).convert()
    rng = random.Random(71)
    road_width = lanes * lane_width
    right = left + road_width
    tile.fill((100, 151, 81))
    rect, line = pygame.draw.rect, pygame.draw.line
    for _ in range(850):
        x, y = rng.randrange(width), rng.randrange(height)
        color = rng.choice(((104, 155, 84), (94, 147, 78), (110, 156, 81)))
        pygame.draw.ellipse(tile, color, (x, y, rng.randrange(15, 65), rng.randrange(8, 33)))
    for _ in range(10000):
        x, y = rng.randrange(width), rng.randrange(height)
        line(tile, rng.choice(((79, 136, 76), (133, 170, 87))), (x, y), (x + 1, y - 3))

    rect(tile, (122, 123, 96), (left - 19, 0, road_width + 38, height))
    rect(tile, (79, 84, 80), (left - 15, 0, road_width + 30, height))
    rect(tile, (45, 51, 58), (left - 10, 0, road_width + 20, height))
    rect(tile, (58, 64, 71), (left, 0, road_width, height))
    for lane in range(lanes):
        center = left + lane_width * lane + lane_width // 2
        for x in (center - 24, center + 24):
            rect(tile, (55, 61, 68), (x - 10, 0, 20, height))
        for y in range(300, height, 960):
            sign = -1 if lane < lanes // 2 else 1
            points = [(-5, -27), (5, -27), (5, 4), (16, 4), (0, 27), (-16, 4), (-5, 4)]
            pygame.draw.polygon(tile, (107, 113, 117), [(center + a, y + b * sign) for a, b in points])
    for _ in range(19000):
        x, y = rng.randrange(left, right), rng.randrange(height)
        tile.set_at((x, y), rng.choice(((47, 52, 58), (76, 80, 86))))
    for i in range(lanes + 1):
        x = left + i * lane_width
        if i in (0, lanes):
            line(tile, PAPER, (x, 0), (x, height), 4)
        else:
            color = GOLD if i == lanes // 2 else PAPER
            for y in range(0, height, 60):
                line(tile, color, (x, y), (x, y + 30), 4)

    for edge, sign in ((left, -1), (right, 1)):
        for y in range(30, height, 120):
            x = edge + sign * 26
            rect(tile, (56, 93, 58), (x - 1, y + 3, 9, 15), border_radius=3)
            rect(tile, PAPER, (x - 4, y, 8, 15), border_radius=2)
            rect(tile, (227, 106, 53), (x - 4, y + 4, 8, 5))
        for _ in range(240):
            x = edge + sign * rng.randint(39, left)
            y = rng.randint(5, height - 5)
            for dx, dy in ((0, 0), (4, -2), (-3, 4)):
                pygame.draw.circle(tile, rng.choice((GOLD, PAPER)), (x + dx, y + dy), 1)
        for _ in range(85):
            radius = rng.randint(12, 49)
            x = edge + sign * rng.randint(40 + radius * 3 // 2, left)
            y = rng.randrange(height)
            state = rng.getstate()
            tree(tile, rng, x, y, radius)
            if min(y, height - y) < radius * 2:
                rng.setstate(state)
                tree(tile, rng, x, y + (height if y < height // 2 else -height), radius)
    return tile


@lru_cache(maxsize=256)
def label_image(font, text, color):
    return font.render(text, True, color)


class RoadView:
    def __init__(self, screen, left, lane_width, lanes):
        self.screen = screen
        self.width, self.height = screen.get_size()
        self.centers = [left + (lane + 0.5) * lane_width for lane in range(lanes)]
        self.tile = landscape(self.width, left, lane_width, lanes)
        self.small = pygame.font.SysFont("Segoe UI", 16)
        self.bold = pygame.font.SysFont("Segoe UI", 16, bold=True)
        self.title = pygame.font.SysFont("Arial", 26, bold=True, italic=True)
        self.digits = pygame.font.SysFont("Arial", 62, bold=True)
        self.controls = self.control_panel()
        self.agent_controls = self.control_panel(agent=True)

    def label(self, text, x, y, color=PAPER, font=None, anchor="midleft", surface=None):
        image = label_image(font or self.small, text, color)
        target = self.screen if surface is None else surface
        target.blit(image, image.get_rect(**{anchor: (x, y)}))

    def panel(self, x, y, width, height):
        rect = pygame.Rect(x, y, width, height)
        pygame.draw.rect(self.screen, (38, 62, 50), rect.move(0, 4), border_radius=16)
        pygame.draw.rect(self.screen, INK, rect, border_radius=16)
        pygame.draw.rect(self.screen, (55, 75, 79), rect, 1, border_radius=16)

    def control_panel(self, agent=False):
        panel = pygame.Surface((290, 306 if agent else 399), pygame.SRCALPHA)
        pygame.draw.rect(panel, INK, panel.get_rect(), border_radius=16)
        self.label("CONTROLS", 20, 27, MINT, self.bold, surface=panel)
        driving = (("X", "Reset agent"),) if agent else (
            ("W   ↑", "Accelerate"), ("S   ↓", "Brake / reverse"),
            ("A D   ← →", "Steer"),
        )
        rows = driving + (
            ("P", "Drive manually" if agent else "PPO agent"),
            ("SPACE", "Pause / resume"),
            ("F", "Recover car"), ("R", "Restart"), ("N", "New traffic seed"),
            ("H", "Hitboxes & steering"), ("V", "Vehicle speeds"), ("ESC", "Exit"),
        )
        for i, (keys, action) in enumerate(rows):
            y = 61 + i * (27 if agent else 31)
            pygame.draw.rect(panel, (43, 61, 71), (18, y - 12, 90, 25), border_radius=6)
            self.label(keys, 63, y, PAPER, self.bold, "center", panel)
            self.label(action, 122, y, surface=panel)
        return panel

    def policy_panel(self, episode, checkpoint, cycles):
        x = self.width - 314
        left, right = x + 20, x + 270
        self.panel(x, 24, 290, 476)
        self.label("PPO AGENT", left, 52, MINT, self.bold)
        status = "CHECKPOINT" if checkpoint else "UNTRAINED"
        badge = MINT if checkpoint else GOLD
        pygame.draw.rect(self.screen, (43, 61, 71), (right - 120, 38, 120, 28), border_radius=7)
        self.label(status, right - 60, 52, badge, self.bold, "center")
        pygame.draw.line(self.screen, (55, 75, 79), (left, 78), (right, 78))
        self.label("Action probabilities", left, 102, PAPER, self.bold)
        pygame.draw.circle(self.screen, GOLD, (right - 71, 102), 4)
        self.label("Sampled", right, 102, GOLD, self.small, "midright")

        for i, (label, _, _) in enumerate(episode.ACTIONS):
            y = 136 + 33 * i
            chosen = i == episode.action
            color = GOLD if chosen else PAPER
            font = self.bold if chosen else self.small
            self.label(label, left, y, color, font)
            if chosen:
                pygame.draw.circle(self.screen, GOLD, (right - 71, y), 4)
            pygame.draw.rect(self.screen, (49, 67, 76), (left, y + 13, 250, 5), border_radius=3)
            if episode.probabilities:
                p = episode.probabilities[i]
                self.label(f"{p:.1%}", right, y, color, font, "midright")
                width = round(250 * p)
                if width:
                    pygame.draw.rect(self.screen, GOLD if chosen else MINT,
                                     (left, y + 13, width, 5), border_radius=3)

        pygame.draw.line(self.screen, (55, 75, 79), (left, 431), (right, 431))
        self.label(f"Episode {episode.number} reward", left, 452, MUTED)
        self.label(f"{episode.total_reward:+.2f}", right, 452, PAPER, self.bold, "midright")
        self.label("Training cycles", left, 478, MUTED)
        self.label(f"{cycles:,}", right, 478, MINT, self.bold, "midright")
        self.screen.blit(self.agent_controls, (x, 520))

    def instruments(self, sim, paused, fps, agent):
        car = sim.player
        self.panel(24, 24, 290, 203)
        for x in (47, 57):
            pygame.draw.polygon(self.screen, MINT, [(x, 63), (x + 6, 63), (x + 13, 44), (x + 7, 44)])
        self.label("ROADIES", 77, 54, PAPER, self.title)
        state = "REVERSE" if car.speed < 0 else "DRIVE"
        if agent:
            state = "AGENT"
        if paused:
            state = "PAUSED"
        self.label(state, 293, 54, GOLD if paused else MINT, self.bold, "midright")
        speed = abs(car.speed) * 3.6 / PIXELS_PER_METER
        self.label(f"{speed:02.0f}", 43, 111, PAPER, self.digits)
        self.label("KM/H", 130, 125, MUTED, self.bold)
        self.label(f"{sim.trip / PIXELS_PER_METER:.0f} m", 292, 110, PAPER, self.bold, "midright")
        self.label("TRIP", 292, 132, MUTED, anchor="midright")
        filled = round(abs(car.speed) * 25 / car.vehicle.max_speed)
        for i in range(25):
            color = MINT if i < filled else (49, 67, 76)
            pygame.draw.rect(self.screen, color, (45 + 10 * i, 158, 7, 12), border_radius=2)
        self.label(f"Seed  {sim.seed}", 45, 197, MUTED)
        self.label(f"{sim.simulation_time:.1f} s   {fps:.0f} FPS", 292, 197, MUTED, anchor="midright")

        traffic = [v for v in sim.vehicles if v is not car]
        counts = [0] * len(self.centers)
        for other in traffic:
            lane = min(range(len(counts)), key=lambda i: abs(self.centers[i] - other.x))
            counts[lane] += 1
        y = self.height - 240
        self.panel(24, y, 290, 216)
        self.label("TRAFFIC", 45, y + 27, MINT, self.bold)
        self.label(f"{len(traffic)} vehicles", 292, y + 27, PAPER, self.bold, "midright")
        average = sum(v.speed for v in traffic) / max(1, len(traffic))
        rows = (
            ("Bikes / trucks", f"{sum(v.is_bike for v in traffic)} / {sum(v.is_truck for v in traffic)}"),
            ("Average speed", f"{average:.0f} px/s"),
            ("Lane counts", "   ".join(map(str, counts))),
            ("Overtakes", sim.passes),
            ("Opposite lane", sim.opposite_passes),
            ("Collisions", sim.collisions),
        )
        for i, (name, value) in enumerate(rows):
            self.label(name, 45, y + 61 + i * 25, MUTED)
            self.label(str(value), 292, y + 61 + i * 25, PAPER, self.bold, "midright")

    def draw(self, sim, paused, show_boxes, show_speeds, fps, episode=None, checkpoint=False, cycles=0):
        offset = round(sim.scroll) % self.tile.get_height()
        self.screen.blit(self.tile, (0, offset - self.tile.get_height()))
        self.screen.blit(self.tile, (0, offset))
        for car in sim.vehicles:
            car.draw(self.screen, self.small, show_boxes, show_speeds)

        player = sim.player
        center, side, nose = player.box
        x = round(center.x)
        y = round(center.y - abs(side.y) - abs(nose.y)) - 13
        y -= 22 * (int(show_speeds) + int(show_boxes))
        color = GOLD if player.flash else MINT
        pygame.draw.polygon(self.screen, color, [(x - 7, y - 3), (x + 7, y - 3), (x, y + 5)])
        pygame.draw.rect(self.screen, color, (x - 24, y - 24, 48, 22), border_radius=6)
        self.label("PPO" if episode else "YOU", x, y - 14, INK, self.bold, "center")
        self.instruments(sim, paused, fps, episode is not None)
        if episode:
            self.policy_panel(episode, checkpoint, cycles)
            if episode.end_reason and not paused:
                self.panel(self.width // 2 - 155, self.height - 93, 310, 69)
                self.label(episode.end_reason, self.width // 2, self.height - 72, GOLD, self.bold, "center")
                self.label("Starting a new episode", self.width // 2, self.height - 46, PAPER, self.small, "center")
        else:
            self.screen.blit(self.controls, (self.width - 314, 24))
        if not episode and sim.blocked > 0.4 and not paused:
            self.panel(self.width // 2 - 104, self.height - 77, 208, 46)
            self.label("Press F to recover", self.width // 2, self.height - 54, GOLD, self.bold, "center")
        if paused:
            x, y = self.width // 2, self.height // 2
            self.panel(x - 135, y - 51, 270, 102)
            self.label("PAUSED", x, y - 16, MINT, self.title, "center")
            self.label("Press Space to resume", x, y + 18, PAPER, self.small, "center")
