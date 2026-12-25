import argparse
import math
import random

import pygame

from agents.paths import checkpoint_path
from rendering.road_view import PIXELS_PER_METER, RoadView
from vehicles.auto import Auto
from vehicles.bike import Bike
from vehicles.car import Car
from vehicles.thar import Thar
from vehicles.truck import Truck


WIDTH, HEIGHT = 1200, 850
FPS = 60
DT = 1.0 / FPS
FIXED_SEED = None
LANE_COUNT, LANE_WIDTH = 4, 112
ROAD_WIDTH = LANE_COUNT * LANE_WIDTH
ROAD_LEFT = (WIDTH - ROAD_WIDTH) // 2
ROAD_RIGHT = ROAD_LEFT + ROAD_WIDTH
CENTERS = [ROAD_LEFT + (i + 0.5) * LANE_WIDTH for i in range(LANE_COUNT)]
DIRECTIONS = (-1, -1, 1, 1)
PASS_LANE = (1, 2, 1, 2)
INNER = (1, 2)
OUTER = (0, 3)
BIKE_SPACING = 37
BIKE_OFFSETS = (-BIKE_SPACING, 0, BIKE_SPACING)

MIN_VEHICLES, MAX_VEHICLES = 12, 13
MIN_GAP, SPAWN_GAP = 10, 18
MIN_HEADWAY, MAX_HEADWAY = 0.36, 0.70
MERGE_HEADWAY = 0.17
MIN_PASS_SPEED = 40
PASS_ADVANTAGE = 15
OVERTAKE_LOOKAHEAD = 1.2
DECISION_STEPS, REACTION_STEPS = 6, 12
MIN_MERGE_TIME = 0.9
PASS_COOLDOWN = 0.75
COLLISION_COOLDOWN = 1.5
COLLISION_FLASH_TIME = 0.5
COLLISION_SPEED_FACTOR = 0.72
VEHICLE_SCALE = 1.5
TYPES = (
    (Car, ("green",)), (Car, ("yellow",)), (Car, ("red",)),
    (Bike, ()), (Truck, ()), (Thar, ()), (Auto, ()),
)
WEIGHTS = (3, 3, 3, 11, 1, 2, 3)

YELLOW = (255, 210, 0)
CYAN = (0, 220, 255)
RED = (255, 60, 60)
ORANGE = (255, 155, 40)
Vec = pygame.Vector2


def clamp(value, low, high):
    return max(low, min(high, value))


def generate_seed():
    return random.SystemRandom().randrange(100_000_000)


def boxes_touch(first, second):
    center_a, side_a, nose_a = first
    center_b, side_b, nose_b = second
    delta = center_b - center_a
    axes = (side_a, nose_a, side_b, nose_b)
    for axis in axes:
        extent = sum(abs(axis.dot(v)) for v in axes)
        if abs(axis.dot(delta)) >= extent - 1e-7:
            return False
    return True


class TrafficVehicle:
    def __init__(self, rng, model=None):
        kind, args = model or rng.choices(TYPES, weights=WEIGHTS, k=1)[0]
        self.seed = rng.randrange(100_000_000)
        self.name = f"{args[0].title()} Car" if kind is Car else kind.__name__
        self.vehicle = kind(0, 0, *args, seed=self.seed)
        v = self.vehicle
        self.is_bike = isinstance(v, Bike)
        self.is_truck = isinstance(v, Truck)
        scale = 1.0 if self.is_truck else VEHICLE_SCALE
        self.width = v.width = int(v.width * scale + 0.5)
        self.height = v.height = int(v.height * scale + 0.5)

        self.cruise = v.max_speed * rng.uniform(0.65, 1.0)
        self.speed = self.cruise * rng.uniform(0.8, 1.0)
        self.headway = rng.uniform(MIN_HEADWAY, MAX_HEADWAY)
        self.desired = None
        self.leader = None
        self.returning = False
        self.progress = 0.0
        self.yield_speed = math.inf
        self.cooldown = self.flash = 0.0

        self.wheelbase = 0.65 * self.height
        self.lock = math.radians(v.max_steering_angle)
        self.rate = math.radians(v.turn_rate)
        self.yaw = 0.0
        self.steer = 0.0

    @property
    def sprite(self):
        return self.vehicle.sprite

    def place(self, lane, offset, front):
        self.lane = lane
        self.direction = DIRECTIONS[lane]
        self.dest = PASS_LANE[lane]
        self.home_x = self.x = CENTERS[lane] + offset
        self.front = float(front)
        self.shift = CENTERS[self.dest] - self.home_x
        distance = abs(self.shift)
        self.span = max(
            3.0 * distance,
            math.sqrt(7.0 * self.wheelbase * distance / math.tan(self.lock)),
            (54.0 * self.wheelbase * distance * self.vehicle.max_speed / self.rate) ** (1 / 3),
        )
        self.straight_axes = Vec(self.width / 2, 0), Vec(0, self.direction * self.height / 2)
        self.box = self.pose(self.x, self.front, self.yaw)
        self.set_bounds()
        self.sync()

    @property
    def rear(self):
        return self.front - self.height

    @property
    def passing(self):
        return self.leader is not None

    @property
    def borrowed(self):
        return self.passing and self.lane in INNER

    @property
    def target_lane(self):
        return self.lane if self.returning else self.dest

    @property
    def box_color(self):
        if self.flash > 0 or not self.passing:
            return RED
        return YELLOW if self.borrowed else ORANGE

    def overlaps_x(self, other, x=None):
        x = self.x if x is None else x
        return abs(x - other.x) < (self.width + other.width) / 2

    def finish_return(self):
        self.leader = None
        self.returning = False
        self.cooldown = max(self.cooldown, PASS_COOLDOWN)
        self.yield_speed = math.inf

    def pose(self, x, front, yaw):
        distance = front - self.height / 2
        y = distance if self.direction == 1 else HEIGHT - distance
        if not yaw:
            return Vec(x, y), *self.straight_axes
        sn, cs = math.sin(yaw), math.cos(yaw)
        side = Vec(cs, -self.direction * sn) * (self.width / 2)
        nose = Vec(sn, self.direction * cs) * (self.height / 2)
        return Vec(x, y), side, nose

    def set_bounds(self):
        _, side, nose = self.box
        self.half_x = abs(side.x) + abs(nose.x)
        self.half_y = abs(side.y) + abs(nose.y)

    def sync(self):
        v = self.vehicle
        v.position.update(self.box[0])
        base = 0 if self.direction == -1 else 180
        v.angle = (base - self.direction * math.degrees(self.yaw)) % 360
        v.steering_angle = -self.direction * math.degrees(self.steer)
        v.velocity.update(
            self.speed * math.sin(self.yaw),
            self.direction * self.speed * math.cos(self.yaw),
        )

    def advance(self, distance, demand, dt):
        demand = clamp(demand, -self.lock, self.lock)
        step = self.rate * dt
        steering = self.steer + clamp(demand - self.steer, -step, step)
        yaw = self.yaw + distance * math.tan(steering) / self.wheelbase
        mid = (self.yaw + yaw) / 2
        x = self.x + distance * math.sin(mid)
        front = self.front + distance * math.cos(mid)
        return x, front, yaw, steering

    def proposal(self, dt):
        distance = self.speed * dt
        if distance <= 1e-10:
            return self.x, self.front, self.progress, self.yaw, self.steer
        if not self.passing or (not self.returning and self.progress >= 1):
            return self.x, self.front + distance, self.progress, 0.0, 0.0

        sign = -1 if self.returning else 1
        remaining = self.progress if self.returning else 1 - self.progress
        arc = min(distance, self.span * remaining)
        if arc < 1e-10:
            return self.x, self.front + distance, float(not self.returning), 0.0, 0.0

        progress = clamp(self.progress + sign * arc / self.span, 0.0, 1.0)
        if progress < 1e-9:
            progress = 0.0
        elif progress > 1 - 1e-9:
            progress = 1.0

        lateral = sign * 2 * self.shift / self.span * math.sin(math.pi * progress) ** 2
        target_yaw = math.asin(clamp(lateral, -1.0, 1.0))
        demand = math.atan(self.wheelbase * (target_yaw - self.yaw) / arc)
        x, front, yaw, steering = self.advance(arc, demand, dt)
        front += distance - arc
        if progress in (0.0, 1.0):
            x = self.home_x if progress == 0.0 else CENTERS[self.dest]
            yaw = 0.0
        return x, front, progress, yaw, steering

    def draw(self, screen, small_font, show_boxes, show_speeds):
        center, side, nose = self.box
        angle = self.vehicle.angle
        image = pygame.transform.rotate(self.sprite, -angle) if angle else self.sprite
        screen.blit(image, image.get_rect(center=(round(center.x), round(center.y))))

        if show_boxes or self.flash > 0:
            corners = [
                center + nose + side, center + nose - side,
                center - nose - side, center - nose + side,
            ]
            pygame.draw.polygon(screen, self.box_color, corners, 4 if self.flash else 2)
        if show_boxes:
            tip = center + nose
            wheel = nose.normalize().rotate(self.vehicle.steering_angle)
            pygame.draw.line(screen, CYAN, tip, tip + wheel * 20, 3)
        if show_speeds:
            label = small_font.render(f"{self.speed:.0f}", True, CYAN, (17, 29, 37))
            top = center.y - abs(side.y) - abs(nose.y)
            if show_boxes and self.direction == -1:
                top -= 22
            screen.blit(label, label.get_rect(midbottom=(round(center.x), round(top - 2))))


class PlayerCar(TrafficVehicle):
    def __init__(self):
        super().__init__(random.Random(0), (Car, ("red",)))
        self.name = "Player"
        self.speed = self.turn = 0.0
        self.cruise = self.vehicle.max_speed = 410.0
        self.lock = math.radians(35)
        self.rate = math.radians(390)
        self.place(1, 0, HEIGHT * 0.27 + self.height / 2)
        self.anchor = self.front

        self.vehicle.player_paint = True

    def drive(self, throttle, turn):
        self.turn = turn
        if self.speed * throttle < 0:
            target, rate = 0, 490
        elif throttle > 0:
            target, rate = self.vehicle.max_speed, 185
        elif throttle < 0:
            target, rate = -90, 115
        else:
            target, rate = 0, 80
        self.speed += clamp(target - self.speed, -rate * DT, rate * DT)

    def proposal(self, dt):
        distance = self.speed * dt
        direction = -1 if distance < 0 else 1
        room = self.x - ROAD_LEFT if self.turn < 0 else ROAD_RIGHT - self.x
        max_heading = min(math.radians(35), max(0, room - self.width / 2 - 8) / 90)
        heading = direction * self.turn * max_heading
        demand = math.atan(self.wheelbase * (heading - self.yaw) / 38)
        x, front, yaw, steer = self.advance(distance, direction * demand, dt)

        half = (self.width * math.cos(yaw) + self.height * abs(math.sin(yaw))) / 2
        bounded = clamp(x, ROAD_LEFT + half, ROAD_RIGHT - half)
        return bounded, front, 0.0, yaw, steer


class TrafficSimulation:
    def __init__(self, seed):
        self.seed = seed
        self.rng = random.Random(seed)
        self.vehicles = []
        self.pending = None
        self.steps = 0
        self.passes = self.opposite_passes = self.collisions = 0
        self.contacts = set()
        self.scroll = self.trip = self.camera_speed = 0.0
        self.blocked = 0.0
        self.player = PlayerCar()
        self.initial_traffic()
        self.vehicles = [
            v for v in self.vehicles
            if v.lane != self.player.lane or v.rear > self.player.front + 180
        ][:MAX_VEHICLES - 1]
        self.vehicles.append(self.player)

    @property
    def simulation_time(self):
        return self.steps * DT

    def add(self, car, lane, offset, front):
        car.place(lane, offset, front)
        self.vehicles.append(car)

    def initial_traffic(self):
        batch = [TrafficVehicle(self.rng) for _ in range(MAX_VEHICLES)]

        lane = self.rng.choice(INNER)
        fast = max(batch, key=lambda car: car.vehicle.max_speed)
        batch.remove(fast)
        slow = min(batch, key=lambda car: car.speed)
        batch.remove(slow)
        fast.speed = min(fast.speed, slow.speed + 38)
        start = fast.height + self.rng.uniform(4, 14)
        self.add(fast, lane, 0, start)
        self.add(slow, lane, 0, start + slow.height + self.rng.uniform(42, 56))

        groups = []
        while batch:
            row = [batch.pop()]
            if row[0].is_bike:
                companions = [car for car in batch if car.is_bike][:2]
                row.extend(companions)
                for car in companions:
                    batch.remove(car)
            groups.append(row)

        lanes = list(OUTER)
        self.rng.shuffle(lanes)
        self.rng.shuffle(groups)
        for index, lane in enumerate(lanes):
            rows = groups[index::2]
            heights = [max(car.height for car in row) for row in rows]
            spacing = max(MIN_GAP, (HEIGHT - sum(heights)) / (len(rows) + 1))
            front = 0
            for row, height in zip(rows, heights):
                front += spacing + height
                for j, car in enumerate(row):
                    offset = (j - (len(row) - 1) / 2) * BIKE_SPACING
                    self.add(car, lane, offset, front)

    def recover_player(self):
        car = self.player
        choices = []
        for lane, direction in enumerate(DIRECTIONS):
            if direction != -1:
                continue
            center, side, nose = car.pose(CENTERS[lane], car.anchor, 0)
            clearance = center, side * 1.1, nose * 1.5
            blocked = [v for v in self.vehicles if v is not car and boxes_touch(clearance, v.box)]
            choices.append((len(blocked), lane, blocked))
        _, lane, blocked = min(choices)
        self.vehicles = [v for v in self.vehicles if v not in blocked]
        car.speed = car.steer = car.yaw = car.flash = 0.0
        car.place(lane, 0, car.anchor)
        self.blocked = self.camera_speed = 0.0
        self.contacts = {pair for pair in self.contacts if car not in pair}

    def spawn_position(self, car):
        best, best_score = None, -math.inf
        quiet_lane = 1 + (self.steps // 480) % 2
        offsets = BIKE_OFFSETS if car.is_bike else (0,)
        for lane, center in enumerate(CENTERS):
            if any(v.borrowed and v.dest == lane for v in self.vehicles):
                continue
            occupants = [
                v for v in self.vehicles if v.lane == lane or (v.passing and v.dest == lane)
            ]
            from_ahead = car.speed + DIRECTIONS[lane] * self.camera_speed < 0
            front = HEIGHT + car.height if from_ahead else 0
            if from_ahead:
                near_edge = [v for v in occupants if v.front > HEIGHT - SPAWN_GAP]
            else:
                near_edge = [v for v in occupants if v.rear < SPAWN_GAP]
            for offset in offsets:
                x = center + offset
                if any(v.passing or car.overlaps_x(v, x) for v in near_edge):
                    continue
                score = self.rng.uniform(0, 1.4) - 0.75 * len(occupants)
                if lane == quiet_lane:
                    score -= 6
                if car.is_bike:
                    score += 3 * sum(v.is_bike and v.front < 105 for v in occupants)
                if score > best_score:
                    best, best_score = (lane, offset, front), score
        return best

    def spawn(self):
        while len(self.vehicles) < MAX_VEHICLES:
            if len(self.vehicles) >= MIN_VEHICLES and self.steps % 9:
                return
            if self.pending is None:
                self.pending = TrafficVehicle(self.rng)
            car = self.pending
            position = self.spawn_position(car)
            if position is None:
                return

            lane, offset, front = position
            if front == 0:
                x = CENTERS[lane] + offset
                for other in self.vehicles:
                    if other.direction == DIRECTIONS[lane] and car.overlaps_x(other, x):
                        entry_speed = other.speed + 0.6 * max(0, other.rear - MIN_GAP)
                        car.speed = min(car.speed, max(0, entry_speed))
            self.add(car, lane, offset, front)
            self.pending = None

    def can_merge(self, car, lane):
        duration = max(MIN_MERGE_TIME, car.span / max(MIN_PASS_SPEED, car.speed))
        for other in self.vehicles:
            if other is car or other.lane != lane:
                continue
            if other.direction != car.direction:
                if HEIGHT - other.rear > car.rear - MIN_GAP:
                    return False
                continue
            ahead, behind = (car, other) if car.front >= other.front else (other, car)
            closing = max(0, behind.speed - ahead.speed)
            required = MIN_GAP + MERGE_HEADWAY * behind.speed + closing * duration
            if ahead.rear - behind.front < required:
                return False
        return True

    def opposite_lane_safe(self, car, leader, yielding):
        advantage = car.vehicle.max_speed - yielding
        if advantage < 35:
            return False
        clearance = MIN_GAP + MERGE_HEADWAY * yielding
        duration = (
            0.55 + (leader.front - car.rear + clearance) / advantage
            + 0.5 * advantage / car.vehicle.acceleration_rate
        )
        start = max(leader.front + duration * yielding + clearance, car.front + car.span)
        if start + car.span > HEIGHT + car.height / 2:
            return False

        room = car.height + 2 * MIN_GAP + 0.25 * car.vehicle.max_speed
        return not any(
            other.lane == car.lane and other.front > leader.front
            and car.overlaps_x(other, car.home_x) and other.rear - leader.front < room
            for other in self.vehicles
        )

    def plan_pass(self, car):
        if car.passing or car.cooldown > 0 or car.speed < MIN_PASS_SPEED:
            return
        if not 50 <= car.front <= HEIGHT - 190 or car.front + 0.8 * car.span > HEIGHT:
            return
        lanes = (car.lane, car.dest)
        if any(v.passing and (v.lane in lanes or v.dest in lanes) for v in self.vehicles):
            return

        candidates = (
            other for other in self.vehicles
            if other.lane == car.lane and other.direction == car.direction
            and other.front > car.front and car.overlaps_x(other)
        )
        leader = min(candidates, key=lambda v: v.front, default=None)
        if leader is None or car.cruise < leader.speed + PASS_ADVANTAGE:
            return
        if leader.rear - car.front > max(115, car.speed * OVERTAKE_LOOKAHEAD):
            return

        target = CENTERS[car.dest]
        for other in self.vehicles:
            if other.lane != car.lane or other is car:
                continue
            alongside = car.front > other.rear and other.front > car.rear
            if alongside and abs(other.x - target) < abs(car.x - target):
                return
        if not self.can_merge(car, car.dest):
            return

        yielding = 0.8 * min(leader.speed, leader.cruise)
        if car.lane in INNER:
            if not self.opposite_lane_safe(car, leader, yielding):
                return
        elif any(
            v.lane == car.dest and v.front > car.front
            and v.rear < leader.rear + 40 and v.speed < leader.speed + 10
            for v in self.vehicles
        ):
            return

        car.leader = leader
        car.yield_speed = yielding
        car.progress = 0.0
        car.returning = False

    def check_return(self, car):
        if not car.passing or car.returning or car.progress < 1.0:
            return
        cleared = car.rear > car.leader.front + MIN_GAP
        if not cleared and car.leader in self.vehicles:
            return
        if not self.can_merge(car, car.lane):
            return
        if cleared:
            self.passes += 1
            if car.borrowed:
                self.opposite_passes += 1
        car.returning = True

    def update_speed(self, car, ahead, borrowers):
        v = car.vehicle
        if self.steps % REACTION_STEPS == 0 or car.desired is None:
            desired = v.max_speed if car.passing and not car.returning else car.cruise
            for other in ahead:
                if other.direction != car.direction:
                    continue
                entering = other.passing and other.target_lane == car.lane
                merging = car.passing and car.target_lane == other.lane
                if entering or merging or car.overlaps_x(other):
                    gap = other.rear - car.front - MIN_GAP
                    desired = min(desired, max(0, gap / car.headway))
            car.desired = desired

        limit = car.desired
        for other in borrowers:
            if other.leader is car:
                limit = min(limit, other.yield_speed)
        change = limit - car.speed
        car.speed += clamp(change, -v.brake_strength * 100 * DT, v.acceleration_rate * DT)
        car.speed = clamp(car.speed, 0, v.max_speed)

    def move(self, car, contacts):
        x, front, progress, yaw, steering = car.proposal(DT)
        candidate = car.pose(x, front, yaw)
        center, side, nose = candidate
        half_x = abs(side.x) + abs(nose.x)
        half_y = abs(side.y) + abs(nose.y)
        for other in self.vehicles:
            if other is car or abs(x - other.x) >= half_x + other.half_x:
                continue
            if abs(center.y - other.box[0].y) >= half_y + other.half_y:
                continue
            if not boxes_touch(candidate, other.box):
                continue
            pair = frozenset((car, other))
            if pair not in self.contacts and pair not in contacts and abs(car.speed) > 5:
                self.collisions += 1
                car.flash = other.flash = COLLISION_FLASH_TIME
                car.cooldown = other.cooldown = COLLISION_COOLDOWN
                other.speed *= COLLISION_SPEED_FACTOR
                other.desired = other.speed
            contacts.add(pair)
            car.speed = car.desired = 0.0
            return

        car.x, car.front, car.progress = x, front, progress
        car.yaw, car.steer, car.box = yaw, steering, candidate
        car.half_x, car.half_y = half_x, half_y
        if car.returning and progress == 0.0:
            car.finish_return()

    def update(self, throttle=0, turn=0):
        previous_x = self.player.x
        self.player.drive(throttle, turn)
        self.vehicles.sort(key=lambda car: car.front, reverse=True)
        for car in self.vehicles:
            if car.cooldown:
                car.cooldown = max(0, car.cooldown - DT)
            if car.flash:
                car.flash = max(0, car.flash - DT)
            self.check_return(car)

        if self.steps % DECISION_STEPS == 0:
            for car in sorted(self.vehicles, key=lambda car: car.lane not in INNER):
                if car is not self.player:
                    self.plan_pass(car)

        borrowers = [car for car in self.vehicles if car.borrowed]
        ahead, contacts = [], set()
        for car in self.vehicles:
            if car is not self.player:
                self.update_speed(car, ahead, borrowers)
            self.move(car, contacts)
            ahead.append(car)
        self.contacts = contacts

        delta = self.player.front - self.player.anchor
        if throttle and not delta and any(self.player in pair for pair in contacts):
            self.blocked += DT
        else:
            self.blocked = 0.0
        self.camera_speed = delta / DT
        self.scroll += delta
        self.trip += math.hypot(delta, self.player.x - previous_x)
        self.player.lane = int((self.player.x - ROAD_LEFT) // LANE_WIDTH)
        for car in self.vehicles:
            car.front += car.direction * delta
            car.box[0].y += delta
            old_velocity = car.vehicle.velocity.copy()
            car.sync()
            car.vehicle.acceleration.update((car.vehicle.velocity - old_velocity) / DT)

        self.vehicles = [car for car in self.vehicles if car.front > 0 and car.rear < HEIGHT]
        self.spawn()
        self.steps += 1


class DrivingEpisode:
    ACTIONS = (
        ("Coast", 0, 0), ("Accelerate", 1, 0), ("Brake", -1, 0),
        ("Steer left", 0, -1), ("Steer right", 0, 1),
        ("Accelerate left", 1, -1), ("Accelerate right", 1, 1),
        ("Brake left", -1, -1), ("Brake right", -1, 1),
    )
    DECISIONS_PER_SECOND = FPS // DECISION_STEPS
    TIME_LIMIT = 30 * DECISIONS_PER_SECOND

    def __init__(self, sim, number=1):
        self.sim = sim
        self.number = number
        self.frames = self.decisions = 0
        self.idle = self.oncoming = 0
        self.total_reward = self.last_step_reward = 0.0
        self.max_reward = self.max_step_reward = -math.inf
        self.start_trip, self.start_position = sim.trip, sim.scroll
        self.start_time = sim.simulation_time
        self.max_speed = abs(sim.player.speed)
        self.end_reason = None
        self.action = None
        self.probabilities = []

    def observation(self):
        car = self.sim.player
        center = car.box[0]
        speed_limit = car.vehicle.max_speed
        state = [
            car.speed / speed_limit,
            2 * (car.x - ROAD_LEFT) / ROAD_WIDTH - 1,
            car.yaw / car.lock,
            car.steer / car.lock,
        ]
        traffic = sorted(
            (v for v in self.sim.vehicles if v is not car),
            key=lambda v: (v.box[0].distance_squared_to(center), v.x, v.box[0].y),
        )
        for other in traffic:
            offset = other.box[0] - center
            velocity = other.vehicle.velocity - car.vehicle.velocity
            state.extend((
                offset.x / ROAD_WIDTH, -offset.y / HEIGHT,
                velocity.x / (2 * speed_limit), -velocity.y / (2 * speed_limit),
                other.width / LANE_WIDTH, other.height / (2 * LANE_WIDTH),
                math.remainder(other.vehicle.angle, 360) / 180, 1.0,
            ))
        state.extend([0.0] * (8 * (MAX_VEHICLES - 1 - len(traffic))))
        return state

    def headway(self):
        car = self.sim.player
        center, side, nose = car.box
        lateral, forward = side.normalize(), nose.normalize()
        risk, blocked = 0.0, False
        for other in self.sim.vehicles:
            if other is car:
                continue
            position, width, length = other.box
            delta = position - center
            ahead = delta.dot(forward)
            across = abs(width.dot(lateral)) + abs(length.dot(lateral))
            if ahead <= 0 or abs(delta.dot(lateral)) >= car.width / 2 + across:
                continue
            gap = ahead - car.height / 2 - abs(width.dot(forward)) - abs(length.dot(forward))
            closing = max(0, car.speed - other.vehicle.velocity.dot(forward))
            safe_gap = MIN_GAP + 0.5 * (car.speed + closing)
            risk = max(risk, clamp(1 - gap / safe_gap, 0, 1))
            blocked |= gap <= MIN_GAP + 0.25 * car.height
        return risk, blocked

    def reward(self, turn, crashed):
        car = self.sim.player
        if crashed:
            self.end_reason = "Collision"
            return -25.0
        risk, blocked = self.headway()
        stopped = car.speed < 1 and not blocked
        self.idle = self.idle + 1 if stopped else 0
        if self.idle >= 3 * self.DECISIONS_PER_SECOND:
            self.end_reason = "Stopped on a clear road"
            return -5.0

        distance = self.sim.scroll - self.start_scroll
        progress = distance / (car.vehicle.max_speed * DT * DECISION_STEPS)
        speed_bonus = max(0.0, progress) ** 2
        reward = progress + speed_bonus - 1.5 * risk
        self.oncoming = self.oncoming + 1 if DIRECTIONS[car.lane] == 1 else 0
        if self.oncoming:
            reward -= 1.25 if self.oncoming > 2 * self.DECISIONS_PER_SECOND else 0.25
        _, side, nose = car.box
        edge = abs(side.x) + abs(nose.x) + 10
        if (turn < 0 and car.x - ROAD_LEFT <= edge) or (turn > 0 and ROAD_RIGHT - car.x <= edge):
            reward -= 0.2
        if stopped:
            reward -= 0.1
        return reward

    def advance(self, action):
        if self.end_reason:
            raise RuntimeError("Start a new episode after termination or truncation")
        if self.frames == 0:
            self.start_scroll = self.sim.scroll
            self.action = action
        _, throttle, turn = self.ACTIONS[self.action]
        if throttle < 0 and self.sim.player.speed <= 0:
            throttle = 0
        self.sim.update(throttle, turn)
        self.max_speed = max(self.max_speed, abs(self.sim.player.speed))
        self.frames += 1
        crashed = any(self.sim.player in pair for pair in self.sim.contacts)
        if self.frames < DECISION_STEPS and not crashed:
            return None

        self.frames = 0
        self.decisions += 1
        reward = self.reward(turn, crashed)
        self.total_reward += reward
        self.last_step_reward = reward
        self.max_reward = max(self.max_reward, self.total_reward)
        self.max_step_reward = max(self.max_step_reward, reward)
        terminated = self.end_reason is not None
        truncated = not terminated and self.decisions >= self.TIME_LIMIT
        if truncated:
            self.end_reason = "Time limit"
        return reward, terminated, truncated

    def metrics(self):
        if self.end_reason is None:
            raise RuntimeError("The episode is still running")
        duration = self.sim.simulation_time - self.start_time
        distance = (self.sim.trip - self.start_trip) / PIXELS_PER_METER
        return {
            "seed": self.sim.seed,
            "max_distance_m": distance,
            "forward_m": (self.sim.scroll - self.start_position) / PIXELS_PER_METER,
            "max_reward": self.max_reward,
            "end_reward": self.total_reward,
            "max_step_reward": self.max_step_reward,
            "last_step_reward": self.last_step_reward,
            "mean_speed_kmh": 3.6 * distance / duration,
            "max_speed_kmh": self.max_speed * 3.6 / PIXELS_PER_METER,
            "duration_s": duration,
            "decisions": self.decisions,
            "outcome": self.end_reason,
        }

    def step(self, action):
        result = self.advance(action)
        while result is None:
            result = self.advance(action)
        return self.observation(), *result

    def drive_frame(self, model):
        if self.frames == 0:
            self.action, self.probabilities = model.drive(self.observation())
        self.advance(self.action)


def load_driver(checkpoint):
    from agents.agent import ActorCritic

    model = ActorCritic()
    if checkpoint:
        model.load(checkpoint)
    return model.eval().requires_grad_(False)


def main(seed=None, agent=False, checkpoint=None):
    model = load_driver(checkpoint) if agent or checkpoint else None
    pygame.init()
    try:
        screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Roadies")
        clock = pygame.time.Clock()
        view = RoadView(screen, ROAD_LEFT, LANE_WIDTH, LANE_COUNT)
        for kind, args in TYPES:
            kind(0, 0, *args, seed=0)
        if seed is None:
            seed = generate_seed() if FIXED_SEED is None else FIXED_SEED
        sim = TrafficSimulation(seed)
        episode = DrivingEpisode(sim) if model is not None else None
        paused = show_boxes = show_speeds = False
        accumulator = 0.0
        restart_delay = 0.0

        while True:
            elapsed = min(clock.tick(FPS) / 1000, 0.1)
            for event in pygame.event.get():
                key = event.key if event.type == pygame.KEYDOWN else None
                if event.type == pygame.QUIT or key == pygame.K_ESCAPE:
                    return
                if key == pygame.K_SPACE:
                    paused = not paused
                elif key == pygame.K_p:
                    if model is None:
                        model = load_driver(checkpoint)
                        clock.tick()
                    episode = DrivingEpisode(sim) if episode is None else None
                    accumulator = elapsed = 0.0
                elif key == pygame.K_x and episode is not None:
                    checkpoint = None
                    model = load_driver(None)
                    sim = TrafficSimulation(sim.seed)
                    episode = DrivingEpisode(sim)
                    accumulator = elapsed = restart_delay = 0.0
                elif key in (pygame.K_r, pygame.K_n):
                    seed = sim.seed if key == pygame.K_r else generate_seed()
                    sim = TrafficSimulation(seed)
                    if episode:
                        episode = DrivingEpisode(sim, episode.number + 1)
                    accumulator = elapsed = 0.0
                elif key == pygame.K_f and not paused:
                    sim.recover_player()
                    if episode:
                        episode = DrivingEpisode(sim, episode.number + 1)
                elif key == pygame.K_h:
                    show_boxes = not show_boxes
                elif key == pygame.K_v:
                    show_speeds = not show_speeds

            if not paused and episode and episode.end_reason:
                restart_delay -= elapsed
                if restart_delay <= 0:
                    sim = TrafficSimulation(generate_seed())
                    episode = DrivingEpisode(sim, episode.number + 1)
            elif not paused:
                keys = pygame.key.get_pressed()
                forward = keys[pygame.K_w] or keys[pygame.K_UP]
                brake = keys[pygame.K_s] or keys[pygame.K_DOWN]
                left = keys[pygame.K_a] or keys[pygame.K_LEFT]
                right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
                accumulator += elapsed
                while accumulator >= DT:
                    accumulator -= DT
                    if episode is None:
                        sim.update(forward - brake, right - left)
                    else:
                        episode.drive_frame(model)
                        if episode.end_reason:
                            restart_delay = 1.0
                            accumulator = 0.0
                            break

            cycles = model.training_cycles.item() if episode else 0
            view.draw(sim, paused, show_boxes, show_speeds, clock.get_fps(),
                      episode, bool(checkpoint), cycles)
            pygame.display.flip()
    finally:
        pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Roadies. Drive through four lanes of autonomous traffic with WASD, the arrows or a PPO agent.')
    parser.add_argument("--seed", type=int, help="start with this traffic seed")
    parser.add_argument("--agent", action="store_true", help="start in agent mode (P to toggle)")
    parser.add_argument("--checkpoint", type=checkpoint_path, help="weights file or name in checkpoints/")
    args = parser.parse_args()
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error(f'Checkpoint does not exist: {args.checkpoint}')
    main(args.seed, args.agent, args.checkpoint)
