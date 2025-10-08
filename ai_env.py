import math
import numpy as np
from typing import Tuple

from main import Game


class AIEnv:
    def __init__(self, cfg=None, seed: int = None, training: bool = True):
        # Game will handle rendering; AIEnv does not toggle headless
        self.game = Game(cfg=cfg, seed=seed, training=training)
        self.obs = None

    def reset(self, seed: int = None):
        obs = self.game.reset(seed=seed)
        self.obs = obs
        return self._obs_to_array(obs)

    def step(self, action, dt=None):
        # action: (throttle, steer, reverse_flag)
        obs, reward, done, info = self.game.step(action, dt=dt)
        self.obs = obs
        return self._obs_to_array(obs), reward, done, info

    def observation_size(self) -> int:
        # compute size of flattened observation
        sample = self.game._get_observation()
        arr = self._obs_to_array(sample)
        return arr.shape[0]

    def action_spec(self):
        # returns a tuple describing action parts: throttle, steer, reverse_flag
        # throttle and steer are continuous in [-1,1], reverse_flag is boolean
        return {'throttle': (-1.0, 1.0), 'steer': (-1.0, 1.0), 'reverse': (0, 1)}

    def _obs_to_array(self, obs) -> np.ndarray:
        # Flatten rays + car state + checkpoint vector
        rays = np.array(obs['rays'], dtype=np.float32) / self.game.cfg['RAY_MAX_DISTANCE']
        pos = np.array(obs['pos'], dtype=np.float32) / np.array([self.game.width, self.game.height], dtype=np.float32)
        ang = np.array([math.sin(obs['angle']), math.cos(obs['angle'])], dtype=np.float32)
        speed = np.array([obs['speed'] / self.game.cfg['CAR_MAX_SPEED']], dtype=np.float32)
        cp = np.array(obs['next_checkpoint'], dtype=np.float32) / np.array([self.game.width, self.game.height], dtype=np.float32)
        dist = np.array([obs['dist_to_checkpoint'] / math.hypot(self.game.width, self.game.height)], dtype=np.float32)
        return np.concatenate([rays, pos, ang, speed, cp, dist])

    def render(self):
        # call the game's draw method
        self.game.draw()
