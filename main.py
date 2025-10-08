import math
import random
import sys
from typing import List, Tuple

import pygame
import numpy as np
from tensorflow import keras

DEFAULT_CONFIG = {
	'SCREEN_WIDTH': 800,
	'SCREEN_HEIGHT': 600,
	'FPS': 60,

	# Car characteristics
	'CAR_LENGTH': 28,
	'CAR_WIDTH': 14,
	'CAR_MAX_SPEED': 220.0,  # pixels per second
	'CAR_ACCELERATION': 400.0,  # pixels per second^2
	'CAR_FRICTION': 3.0,  # deceleration per second
	'CAR_STEER_SPEED': 3.0,  # radians per second at full steer

	# Rays
	'FRONT_RAY_COUNT': 9,
	'FRONT_RAY_SPREAD_DEG': 90,
	'REAR_RAY_COUNT': 5,
	'REAR_RAY_SPREAD_DEG': 120,
	'RAY_MAX_DISTANCE': 200,
	'RAY_STEP': 4,

	# Game objects
	'NUM_CHECKPOINTS': 4,
	'NUM_OBSTACLES': 11,
	'OBSTACLE_MIN_SIZE': 20,
	'OBSTACLE_MAX_SIZE': 80,
	# minimum distance (pixels) from car center when spawning obstacles
	'OBSTACLE_MIN_DISTANCE': 120,
	# additional padding between obstacle centers when spawning
	'OBSTACLE_PADDING': 40,
	# Reward & episode settings (safer defaults for stable learning)
	'TIME_PENALTY': 0.001,           # penalty per second (small to avoid dominating returns)
	'COLLISION_PENALTY': 0.4,        # penalty per collision (smaller to avoid large negative spikes)
	'CHECKPOINT_REWARD': 2.0,        # main positive reward scaled down for stability
	# Reward shaping coefficients (dense shaping)
	'K_PROGRESS': 0.3,               # weight for progress-to-checkpoint (normalized)
	'PROGRESS_CLIP': 0.2,            # clip per-step progress reward to this range
	'K_ALIGN': 0.1,                  # alignment bonus for pointing toward checkpoint
	'K_SPEED': 0.02,                 # small bonus for moving forward
	'MAX_EPISODE_TIME': 30.0,        # seconds
	'MAX_COLLISIONS': 5,
	# deterministic
	'DETERMINISTIC': False,
}


def clamp(x, a, b):
	return max(a, min(b, x))


def rotated_rect_corners(obs):
	"""Return list of 4 corner (x,y) tuples for rotated rect obs with keys x,y,w,h,angle (radians)."""
	cx = obs['x'] + obs['w'] / 2.0
	cy = obs['y'] + obs['h'] / 2.0
	hw = obs['w'] / 2.0
	hh = obs['h'] / 2.0
	a = obs.get('angle', 0.0)
	ca = math.cos(a)
	sa = math.sin(a)
	corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
	out = []
	for ox, oy in corners:
		rx = ox * ca - oy * sa + cx
		ry = ox * sa + oy * ca + cy
		out.append((rx, ry))
	return out


def point_in_rotated_rect(px, py, obs):
	"""Check whether point (px,py) is inside rotated rect obs."""
	cx = obs['x'] + obs['w'] / 2.0
	cy = obs['y'] + obs['h'] / 2.0
	a = obs.get('angle', 0.0)
	# translate
	tx = px - cx
	ty = py - cy
	# rotate by -a
	ca = math.cos(-a)
	sa = math.sin(-a)
	lx = tx * ca - ty * sa
	ly = tx * sa + ty * ca
	if abs(lx) <= obs['w'] / 2.0 + 1e-6 and abs(ly) <= obs['h'] / 2.0 + 1e-6:
		return True
	return False


def aabb_from_rotated_rect(obs):
	corners = rotated_rect_corners(obs)
	xs = [c[0] for c in corners]
	ys = [c[1] for c in corners]
	minx = min(xs)
	miny = min(ys)
	maxx = max(xs)
	maxy = max(ys)
	return pygame.Rect(int(minx), int(miny), int(maxx - minx), int(maxy - miny))


def circle_vs_rotated_rect_collide(circle_pos, circle_r, obs):
	"""Approximate circle vs rotated rect collision by rotating the circle center into the rect's local space."""
	cx = obs['x'] + obs['w'] / 2.0
	cy = obs['y'] + obs['h'] / 2.0
	a = obs.get('angle', 0.0)
	# translate
	tx = circle_pos[0] - cx
	ty = circle_pos[1] - cy
	# rotate by -a
	ca = math.cos(-a)
	sa = math.sin(-a)
	lx = tx * ca - ty * sa
	ly = tx * sa + ty * ca
	# clamp to rectangle half extents
	hw = obs['w'] / 2.0
	hh = obs['h'] / 2.0
	nx = clamp(lx, -hw, hw)
	ny = clamp(ly, -hh, hh)
	dx = lx - nx
	dy = ly - ny
	return (dx * dx + dy * dy) <= (circle_r * circle_r)


class Car:
	def __init__(self, x: float, y: float, angle: float, cfg: dict):
		self.x = x
		self.y = y
		self.angle = angle  # radians
		self.speed = 0.0
		self.reverse_mode = False
		self.cfg = cfg

	@property
	def pos(self):
		return (self.x, self.y)

	def update(self, throttle: float, steer: float, dt: float):
		# throttle in [-1, 1]
		cfg = self.cfg
		# Apply acceleration
		accel = throttle * cfg['CAR_ACCELERATION']
		# If reverse mode, invert the throttle direction
		if self.reverse_mode:
			accel = -accel

		self.speed += accel * dt
		# friction / drag
		if self.speed > 0:
			self.speed -= cfg['CAR_FRICTION'] * dt
			if self.speed < 0:
				self.speed = 0.0
		elif self.speed < 0:
			self.speed += cfg['CAR_FRICTION'] * dt
			if self.speed > 0:
				self.speed = 0.0

		# clamp speed
		self.speed = clamp(self.speed, -cfg['CAR_MAX_SPEED'], cfg['CAR_MAX_SPEED'])

		# Steering changes angle; steering effect reduces at very low speeds
		steer_effect = steer * cfg['CAR_STEER_SPEED'] * dt * (abs(self.speed) / max(1.0, cfg['CAR_MAX_SPEED']))
		self.angle += steer_effect

		# Move
		dx = math.cos(self.angle) * self.speed * dt
		dy = math.sin(self.angle) * self.speed * dt
		self.x += dx
		self.y += dy

	def toggle_reverse(self):
		self.reverse_mode = not self.reverse_mode


class Game:
	def __init__(self, cfg=None, seed: int = None, training: bool = False):
		self.cfg = DEFAULT_CONFIG.copy()
		if cfg:
			self.cfg.update(cfg)
		self.width = self.cfg['SCREEN_WIDTH']
		self.height = self.cfg['SCREEN_HEIGHT']

		self.training = training

		# deterministic seeding
		self.seed = seed
		if seed is not None or self.cfg.get('DETERMINISTIC', False):
			if seed is None:
				seed = 0
			random.seed(seed)
			try:
				import numpy as _np

				_np.random.seed(seed)
			except Exception:
				pass

		# Pygame init only when not training (avoid creating a window and GUI overhead)
		if not self.training:
			pygame.init()
			# interactive window
			self.screen = pygame.display.set_mode((self.width, self.height))
			pygame.display.set_caption('Simple 2D Car with Rays')
			self.font = pygame.font.SysFont(None, 20)
			# pump events so the OS shows the window immediately
			try:
				pygame.event.pump()
			except Exception:
				pass

			self.clock = pygame.time.Clock()
		else:
			# headless training; no screen/font/clock
			self.screen = None
			self.font = None
			self.clock = None

		self.obstacles: List[dict] = []
		self.checkpoints: List[Tuple[float, float]] = []
		self.car: Car = None
		# during training, spawn obstacles only once to speed up repeating resets
		self._obstacles_initialized = False
		self.reset()

		# Manual mode flag (if True, user controls car via keyboard)
		self.manual = True

	# ---------------------
	# Environment API (for AI)
	# ---------------------
	def reset(self, seed: int = None):
		# optional per-episode seed for reproducibility
		if seed is not None:
			random.seed(seed)
			try:
				import numpy as _np

				_np.random.seed(seed)
			except Exception:
				pass

		# create car in center first so we can keep obstacles away from it
		cx = self.width / 2
		cy = self.height / 2
		self.car = Car(cx, cy, angle=0.0, cfg=self.cfg)

		# spawn obstacles once when training, otherwise recreate each reset
		if not self.training or (self.training and not self._obstacles_initialized):
			min_dist = self.cfg.get('OBSTACLE_MIN_DISTANCE', 120)
			self.obstacles = []
			for _ in range(self.cfg['NUM_OBSTACLES']):
				placed = False
				for _attempt in range(300):
					w = random.randint(self.cfg['OBSTACLE_MIN_SIZE'], self.cfg['OBSTACLE_MAX_SIZE'])
					h = random.randint(self.cfg['OBSTACLE_MIN_SIZE'], self.cfg['OBSTACLE_MAX_SIZE'])
					x = random.randint(0, max(0, self.width - w))
					y = random.randint(0, max(0, self.height - h))
					angle = random.uniform(0, math.pi * 2)
					obs = {'x': float(x), 'y': float(y), 'w': float(w), 'h': float(h), 'angle': angle}
					# distance from car to obstacle center
					ox = obs['x'] + obs['w'] / 2.0
					oy = obs['y'] + obs['h'] / 2.0
					# enforce minimum distance from the car
					if math.hypot(ox - self.car.x, oy - self.car.y) < (min_dist + max(w, h) * 0.5):
						continue
					# avoid overlapping other obstacles (use AABB as quick reject)
					bad = False
					aabb = aabb_from_rotated_rect(obs)
					for er in self.obstacles:
						# quick AABB overlap check
						if aabb.colliderect(aabb_from_rotated_rect(er)):
							bad = True
							break
						# enforce a minimum center-to-center distance to keep spacing between obstacles
						er_cx = er['x'] + er['w']/2.0
						er_cy = er['y'] + er['h']/2.0
						pad = self.cfg.get('OBSTACLE_PADDING', 40)
						if math.hypot(ox - er_cx, oy - er_cy) < (pad + max(w, h) * 0.5 + max(er['w'], er['h'])*0.5):
							bad = True
							break
					if bad:
						continue
					# accept
					self.obstacles.append(obs)
					placed = True
					break
				# fallback: place anyway (may overlap) if couldn't find a spot
				if not placed:
					w = random.randint(self.cfg['OBSTACLE_MIN_SIZE'], self.cfg['OBSTACLE_MAX_SIZE'])
					h = random.randint(self.cfg['OBSTACLE_MIN_SIZE'], self.cfg['OBSTACLE_MAX_SIZE'])
					x = random.randint(0, max(0, self.width - w))
					y = random.randint(0, max(0, self.height - h))
					angle = random.uniform(0, math.pi * 2)
					self.obstacles.append({'x': float(x), 'y': float(y), 'w': float(w), 'h': float(h), 'angle': angle})
			if self.training:
				self._obstacles_initialized = True

		# spawn checkpoints in free space
		self.checkpoints = []
		for _ in range(self.cfg['NUM_CHECKPOINTS']):
			# pass existing checkpoints so new ones stay away from previous ones
			self.checkpoints.append(self._spawn_free_point(min_dist=80, existing_points=self.checkpoints))

		self.next_checkpoint_idx = 0
		self.episode_time = 0.0
		self.collisions = 0
		# used to avoid repeated collision penalties while overlapping
		self.prev_collision = False
		# cumulative reward for the current episode (displayed as score)
		self.episode_reward = 0.0
		# previous distance used for shaping
		cx, cy = self.checkpoints[self.next_checkpoint_idx]
		self.prev_dist_to_checkpoint = math.hypot(cx - self.car.x, cy - self.car.y)

		obs = self._get_observation()
		return obs

	def _spawn_free_point(self, min_dist=60, existing_points=None):
		# find a point not inside obstacles and somewhat away from car
		if existing_points is None:
			existing_points = []
		for _ in range(200):
			x = random.uniform(20, self.width - 20)
			y = random.uniform(20, self.height - 20)
			ok = True
			# don't place inside an obstacle
			for obs in self.obstacles:
				if point_in_rotated_rect(x, y, obs):
					ok = False
					break
			# also enforce a minimum distance from obstacle centers (padding)
			if ok:
				for obs in self.obstacles:
					ox = obs['x'] + obs['w'] / 2.0
					oy = obs['y'] + obs['h'] / 2.0
					min_ok = min_dist + max(obs['w'], obs['h']) * 0.5
					if math.hypot(x - ox, y - oy) < min_ok:
						ok = False
						break
			if not ok:
				continue
			# distance to car
			if math.hypot(x - self.car.x, y - self.car.y) < min_dist:
				continue
			# distance to other checkpoints (if provided)
			for p in existing_points:
				if math.hypot(x - p[0], y - p[1]) < min_dist:
					ok = False
					break
			if not ok:
				continue
			return (x, y)
		# fallback
		return (self.width * 0.1, self.height * 0.1)

	def step(self, action, dt=None):
		# action: (throttle, steer, reverse_flag)
		throttle, steer, rev_flag = action
		if dt is None:
			# base timestep in seconds
			dt = 1.0 / self.cfg['FPS']
			# when running in training mode, allow faster-than-real-time simulation
			if getattr(self, 'training', False):
				dt *= float(self.cfg.get('SIM_SPEED', 1.0))

		self.car.reverse_mode = bool(rev_flag)
		self.car.update(throttle, steer, dt)
		self.episode_time += dt

		reward = 0.0
		done = False

		# keep inside bounds
		if self.car.x < 0:
			self.car.x = 0
			self.car.speed = 0
		if self.car.x > self.width:
			self.car.x = self.width
			self.car.speed = 0
		if self.car.y < 0:
			self.car.y = 0
			self.car.speed = 0
		if self.car.y > self.height:
			self.car.y = self.height
			self.car.speed = 0

		# collisions with obstacles (approximate car as circle)
		car_radius = max(self.cfg['CAR_LENGTH'], self.cfg['CAR_WIDTH']) * 0.6
		# penalty applied this step (initialized to zero so it's always defined)
		col_pen = 0.0
		in_collision = False
		for obs in self.obstacles:
			if circle_vs_rotated_rect_collide((self.car.x, self.car.y), car_radius, obs):
				in_collision = True
				break
		# if we just started colliding, count and penalize once
		if in_collision and not getattr(self, 'prev_collision', False):
			self.collisions += 1
			# push car back a bit
			self.car.speed = -self.car.speed * 0.3
			reward -= self.cfg['COLLISION_PENALTY']
			col_pen = -self.cfg['COLLISION_PENALTY']
		self.prev_collision = in_collision

		# checkpoint handling and distance-based shaping
		cx, cy = self.checkpoints[self.next_checkpoint_idx]
		dist = math.hypot(cx - self.car.x, cy - self.car.y)
		# --- shaping components ---
		# progress: change in distance to next checkpoint (positive when moving closer)
		dist_delta = self.prev_dist_to_checkpoint - dist
		# normalized progress (divide by diagonal length for stability)
		maxd = math.hypot(self.width, self.height)
		progress_raw = (dist_delta / maxd) * self.cfg.get('K_PROGRESS', 1.0)
		# clip per-step progress so it doesn't dominate
		progress_clipped = clamp(progress_raw, -abs(self.cfg.get('PROGRESS_CLIP', 0.5)), abs(self.cfg.get('PROGRESS_CLIP', 0.5)))
		# alignment: dot of heading and direction-to-checkpoint
		dx = cx - self.car.x
		dy = cy - self.car.y
		if dx == 0 and dy == 0:
			align = 1.0
		else:
			dir_len = math.hypot(dx, dy)
			dxn = dx / dir_len
			dyn = dy / dir_len
			# car forward vector
			fx = math.cos(self.car.angle)
			fy = math.sin(self.car.angle)
			align = fx * dxn + fy * dyn
		align_bonus = max(0.0, align) * self.cfg.get('K_ALIGN', 0.1)
		# speed bonus (encourage forward motion)
		speed_bonus = (max(0.0, self.car.speed) / max(1.0, self.cfg.get('CAR_MAX_SPEED', 1.0))) * self.cfg.get('K_SPEED', 0.02)
		# apply configured legacy distance shaping if enabled (kept for compatibility)
		reward += dist_delta * self.cfg.get('DIST_REWARD_SCALE', 0.0)
		# accumulate shaping into reward
		reward += progress_clipped + align_bonus + speed_bonus
		# store current dist for next step
		self.prev_dist_to_checkpoint = dist

		if dist < 24:
			# checkpoint reached
			reward += self.cfg['CHECKPOINT_REWARD']
			# Respawn this checkpoint somewhere else
			self.checkpoints[self.next_checkpoint_idx] = self._spawn_free_point()

			# move to next
			self.next_checkpoint_idx = (self.next_checkpoint_idx + 1) % len(self.checkpoints)
			# reset prev distance for new target
			ncx, ncy = self.checkpoints[self.next_checkpoint_idx]
			self.prev_dist_to_checkpoint = math.hypot(ncx - self.car.x, ncy - self.car.y)

		# time penalty
		reward -= self.cfg['TIME_PENALTY'] * dt

		# Clip per-step reward to avoid extreme spikes that destabilize learning
		# (keeps magnitude bounded; episodes still accumulate)
		reward = clamp(reward, -5.0, 5.0)

		# done conditions
		if self.episode_time >= self.cfg['MAX_EPISODE_TIME']:
			done = True
		if self.collisions >= self.cfg['MAX_COLLISIONS']:
			done = True

		obs = self._get_observation()
		# include reward components for diagnostics
		info = {
			'collisions': self.collisions,
			'episode_time': self.episode_time,
			'reward_components': {
				'progress': float(progress_clipped),
				'align': float(align_bonus),
				'speed': float(speed_bonus),
				'collision': float(col_pen),
				'checkpoint': float(self.cfg['CHECKPOINT_REWARD']) if dist < 24 else 0.0,
				'time_penalty': float(-self.cfg['TIME_PENALTY'] * dt),
			}
		}
		# accumulate episode reward (for display / score)
		try:
			self.episode_reward += reward
		except Exception:
			self.episode_reward = reward
		return obs, reward, done, info

	def _get_observation(self):
		rays = self._cast_rays()
		cx, cy = self.checkpoints[self.next_checkpoint_idx]
		dist_to_checkpoint = math.hypot(cx - self.car.x, cy - self.car.y)
		obs = {
			'rays': rays,
			'pos': (self.car.x, self.car.y),
			'angle': self.car.angle,
			'speed': self.car.speed,
			'next_checkpoint': (cx, cy),
			'dist_to_checkpoint': dist_to_checkpoint,
		}
		return obs

	def _cast_rays(self):
		rays = []
		cfg = self.cfg
		# front fan
		fr_count = cfg['FRONT_RAY_COUNT']
		fr_spread = math.radians(cfg['FRONT_RAY_SPREAD_DEG'])
		for i in range(fr_count):
			a = -fr_spread / 2 + (i / max(1, fr_count - 1)) * fr_spread
			rays.append(self._cast_single_ray(self.car.angle + a))

		# rear fan
		rr_count = cfg['REAR_RAY_COUNT']
		rr_spread = math.radians(cfg['REAR_RAY_SPREAD_DEG'])
		for i in range(rr_count):
			a = math.pi - rr_spread / 2 + (i / max(1, rr_count - 1)) * rr_spread
			rays.append(self._cast_single_ray(self.car.angle + a))

		return rays

	def _cast_single_ray(self, angle: float) -> float:
		cfg = self.cfg
		maxd = cfg['RAY_MAX_DISTANCE']
		step = cfg['RAY_STEP']
		cx, cy = self.car.x, self.car.y
		for d in range(0, int(maxd), step):
			px = cx + math.cos(angle) * d
			py = cy + math.sin(angle) * d
			# out of bounds -> treat as hit
			if px < 0 or px >= self.width or py < 0 or py >= self.height:
				return d
			for obs in self.obstacles:
				if point_in_rotated_rect(px, py, obs):
					return d
		return maxd

	# ---------------------
	# Manual play / rendering
	# ---------------------
	def draw(self):
		if self.screen is None:
			return
		screen = self.screen
		screen.fill((30, 30, 30))

		# draw obstacles (rotated)
		for obs in self.obstacles:
			# create surface for obstacle
			surf = pygame.Surface((int(obs['w']), int(obs['h'])), pygame.SRCALPHA)
			surf.fill((180, 60, 60))
			rot = pygame.transform.rotate(surf, -math.degrees(obs.get('angle', 0.0)))
			rect = rot.get_rect(center=(int(obs['x'] + obs['w'] / 2.0), int(obs['y'] + obs['h'] / 2.0)))
			screen.blit(rot, rect.topleft)

		# draw checkpoints
		for i, (cx, cy) in enumerate(self.checkpoints):
			color = (60, 180, 60) if i == self.next_checkpoint_idx else (60, 120, 60)
			pygame.draw.circle(screen, color, (int(cx), int(cy)), 12)

		# draw rays
		rays = self._cast_rays()
		angs = []
		cfg = self.cfg
		# collect angles in same order
		fr_count = cfg['FRONT_RAY_COUNT']
		fr_spread = math.radians(cfg['FRONT_RAY_SPREAD_DEG'])
		for i in range(fr_count):
			a = -fr_spread / 2 + (i / max(1, fr_count - 1)) * fr_spread
			angs.append(self.car.angle + a)
		rr_count = cfg['REAR_RAY_COUNT']
		rr_spread = math.radians(cfg['REAR_RAY_SPREAD_DEG'])
		for i in range(rr_count):
			a = math.pi - rr_spread / 2 + (i / max(1, rr_count - 1)) * rr_spread
			angs.append(self.car.angle + a)

		for d, a in zip(rays, angs):
			ex = self.car.x + math.cos(a) * d
			ey = self.car.y + math.sin(a) * d
			pygame.draw.line(screen, (200, 200, 50), (self.car.x, self.car.y), (ex, ey), 1)
			pygame.draw.circle(screen, (200, 200, 50), (int(ex), int(ey)), 3)

		# draw car as rotated rectangle
		car_rect = pygame.Surface((self.cfg['CAR_LENGTH'], self.cfg['CAR_WIDTH']), pygame.SRCALPHA)
		car_rect.fill((50, 120, 200))
		rotated = pygame.transform.rotate(car_rect, -math.degrees(self.car.angle))
		rect = rotated.get_rect(center=(int(self.car.x), int(self.car.y)))
		screen.blit(rotated, rect.topleft)

		# info (show current episode score)
		txt = f"Speed: {self.car.speed:.1f}  Reverse:{self.car.reverse_mode}  Collisions:{self.collisions}  Score:{self.episode_reward:.2f}"
		screen.blit(self.font.render(txt, True, (230, 230, 230)), (6, 6))

		pygame.display.flip()

	def run(self):
		running = True
		# AI policy variables
		policy_model = None
		policy_log_std = None
		use_ai = False
		# check command-line flag
		if '--use-ai' in sys.argv:
			use_ai = True
			# try loading model
			loaded = False
			# prefer new .keras format, fall back to legacy .h5 for compatibility
			for path in ('models/policy_best.keras', 'models/policy_best.h5'):
				try:
					policy_model = keras.models.load_model(path)
					try:
						policy_log_std = np.load('models/log_std.npy')
					except Exception:
						policy_log_std = None
					print(f'Loaded policy model from {path}')
					loaded = True
					break
				except Exception:
					continue
			if not loaded:
				print('Could not load policy_best model; running manual.')

		# deterministic flag from CLI
		if '--deterministic' in sys.argv:
			# set deterministic seed if provided
			try:
				seed_idx = sys.argv.index('--deterministic') + 1
				seed_val = int(sys.argv[seed_idx])
			except Exception:
				seed_val = 0
			random.seed(seed_val)
			np.random.seed(seed_val)

		while running:
			dt = self.clock.tick(self.cfg['FPS']) / 1000.0
			for event in pygame.event.get():
				# Quit via window close
				if event.type == pygame.QUIT:
					running = False
				# Some platforms send window events for close
				elif getattr(pygame, 'WINDOWEVENT', None) is not None and event.type == pygame.WINDOWEVENT:
					try:
						if event.event == pygame.WINDOWEVENT_CLOSE:
							running = False
					except Exception:
						pass
				elif event.type == pygame.KEYDOWN:
					# ESC or Q to quit
					if event.key == pygame.K_ESCAPE or event.key == pygame.K_q:
						running = False
					# other key bindings
					if event.key == pygame.K_r:
						self.car.toggle_reverse()
					if event.key == pygame.K_n:
						self.reset()

			if use_ai and policy_model is not None:
				# build observation and run policy
				obs = self._get_observation()
				# flatten observation in-place (avoid constructing AIEnv each frame)
				rays = np.array(obs['rays'], dtype=np.float32) / self.cfg['RAY_MAX_DISTANCE']
				pos = np.array(obs['pos'], dtype=np.float32) / np.array([self.width, self.height], dtype=np.float32)
				ang = np.array([math.sin(obs['angle']), math.cos(obs['angle'])], dtype=np.float32)
				speed = np.array([obs['speed'] / self.cfg['CAR_MAX_SPEED']], dtype=np.float32)
				cp = np.array(obs['next_checkpoint'], dtype=np.float32) / np.array([self.width, self.height], dtype=np.float32)
				dist = np.array([obs['dist_to_checkpoint'] / math.hypot(self.width, self.height)], dtype=np.float32)
				flat = np.concatenate([rays, pos, ang, speed, cp, dist]).astype(np.float32).reshape(1, -1)
				# Some saved Keras models expect named inputs (e.g. 'input_layer'); when that
				# happens calling the model with an anonymous tensor triggers a UserWarning.
				# Try calling the model with a dict mapping the input name -> tensor to avoid
				# the warning while keeping backward compatibility.
				try:
					input_names = getattr(policy_model, 'input_names', None)
					if input_names and len(input_names) == 1:
						name = input_names[0]
						# call with a mapping (works whether the model expects a named input or not)
						mu, rev_logit = policy_model({name: flat})
					else:
						mu, rev_logit = policy_model(flat)
				except Exception:
					# fallback to the original call if the named-input approach fails
					mu, rev_logit = policy_model(flat)
				mu = mu.numpy()[0]
				rev_logit = float(rev_logit.numpy()[0, 0])
				std = np.array(policy_log_std)
				cont_action = np.random.normal(mu, np.exp(std))
				throttle = float(np.clip(cont_action[0], -1, 1))
				steer = float(np.clip(cont_action[1], -1, 1))
				reverse = np.random.rand() < (1.0 / (1.0 + np.exp(-rev_logit)))
				self.step((throttle, steer, bool(reverse)), dt=dt)
			else:
				keys = pygame.key.get_pressed()
				# Manual controls map
				throttle = 0.0
				steer = 0.0
				if keys[pygame.K_w]:
					throttle += 1.0
				if keys[pygame.K_s]:
					throttle -= 1.0
				if keys[pygame.K_a]:
					steer -= 1.0
				if keys[pygame.K_d]:
					steer += 1.0

				self.step((throttle, steer, self.car.reverse_mode), dt=dt)
			self.draw()

		pygame.quit()


def circle_rect_collide(circle_pos, circle_r, rect: pygame.Rect):
	cx, cy = circle_pos
	closest_x = clamp(cx, rect.left, rect.right)
	closest_y = clamp(cy, rect.top, rect.bottom)
	distx = cx - closest_x
	disty = cy - closest_y
	return (distx * distx + disty * disty) <= (circle_r * circle_r)


if __name__ == '__main__':
	# run manual game
	g = Game()
	g.run()

