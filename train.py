import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

try:
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass
        try:
            logical_gpus = tf.config.list_logical_devices('GPU')
            print(f"TensorFlow: detected {len(gpus)} physical GPU(s), {len(logical_gpus)} logical GPU(s)")
        except Exception:
            print(f"TensorFlow: detected {len(gpus)} physical GPU(s)")
    else:
        print("TensorFlow: no GPU detected, using CPU")
except Exception as e:
    print(f"TensorFlow GPU setup error: {e}")

from ai_env import AIEnv

# optional plotting
try:
    import matplotlib.pyplot as plt
    _HAS_PLT = True
except Exception:
    _HAS_PLT = False
import csv
import time

# Trainer settings (customize)
TRAINER_CONFIG = {
    'HIDDEN_SIZES': [32,32],
    'LEARNING_RATE': 5e-5,
    'GAMMA': 0.99,
    'BATCH_EPISODES': 100,  # collect this many episodes before an update
    'MAX_EPISODES': 1000,
    'SAVE_DIR': 'models',
    'RENDER': False,
    'DETERMINISTIC': False,
    'PLOT': True,
    'PLOT_PER_ENV': False,
    # number of parallel environments to collect experience from
    'NUM_ENVS': 10,
    'SIM_SPEED': 10.0,
    # optional entropy bonus to encourage exploration
    'ENTROPY_COEF': 0.01,
    # separate learning rate for the value (critic) network (smaller = more stable)
    'VALUE_LR': 1e-4,
    # gradient clipping (global norm).
    'GRAD_NORM_CLIP': 1.0,
    # adaptive LR settings
    'LR_ADAPT': True,
    'LR_FACTOR': 0.5,
    'LR_PATIENCE': 8,
    'LR_MIN': 1e-6,
    # Optional: allow adaptive LR to grow when performance improves (disabled by default)
    'LR_ADAPT_UP': True,
    'LR_UP_FACTOR': 1.2,
    'LR_MAX': None,
}


def build_policy(obs_dim, hidden_sizes):
    inputs = layers.Input(shape=(obs_dim,))
    x = inputs
    for h in hidden_sizes:
        x = layers.Dense(h, activation='relu')(x)
    # continuous outputs: throttle and steer (tanh)
    mu = layers.Dense(2, activation='tanh')(x)
    # discrete output: reverse logit
    rev_logit = layers.Dense(1, activation=None)(x)
    # initialize log_std smaller (log_std=-1 -> std~=0.37) to reduce initial high-variance actions
    log_std = tf.Variable(initial_value=-1.0 * tf.ones(2), trainable=True, dtype=tf.float32)
    model = keras.Model(inputs=inputs, outputs=[mu, rev_logit])
    return model, log_std


def build_value(obs_dim, hidden_sizes):
    inp = layers.Input(shape=(obs_dim,))
    x = inp
    for h in hidden_sizes:
        x = layers.Dense(h, activation='relu')(x)
    v = layers.Dense(1, activation=None)(x)
    model = keras.Model(inputs=inp, outputs=v)
    return model


def discount_rewards(rewards, gamma):
    discounted = np.zeros_like(rewards, dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = running * gamma + rewards[t]
        discounted[t] = running
    return discounted


def train(cfg=TRAINER_CONFIG):
    num_envs = int(cfg.get('NUM_ENVS', 1))
    # create vector of environments (in-process)
    # If deterministic mode is enabled, give each env a distinct seed (base + i)
    envs = []
    if cfg.get('DETERMINISTIC', False):
        base_seed = int(cfg.get('SEED', 0))
        for i in range(num_envs):
            envs.append(AIEnv(cfg=cfg, seed=base_seed + i, training=True))
    else:
        for i in range(num_envs):
            envs.append(AIEnv(cfg=cfg, seed=None, training=True))
    obs_dim = envs[0].observation_size()

    hidden = cfg.get('HIDDEN_SIZES', [64, 64])
    policy, log_std = build_policy(obs_dim, hidden)
    value_net = build_value(obs_dim, hidden)
    initial_lr = float(cfg.get('LEARNING_RATE', 1e-3))
    lr_var = tf.Variable(initial_lr, dtype=tf.float32)
    def _lr_callable():
        return lr_var
    optimizer = keras.optimizers.Adam(learning_rate=_lr_callable)

    # separate LR for value network
    value_lr = float(cfg.get('VALUE_LR', 1e-4))
    value_lr_var = tf.Variable(value_lr, dtype=tf.float32)
    def _value_lr_callable():
        return value_lr_var
    value_optimizer = keras.optimizers.Adam(learning_rate=_value_lr_callable)
    os.makedirs(cfg.get('SAVE_DIR', 'models'), exist_ok=True)
    best_return = -1e9
    losses = []
    grad_norms = []
    std_history = []
    value_losses = []
    do_plot = bool(cfg.get('PLOT', False)) and _HAS_PLT
    returns_history_by_env = [[] for _ in range(num_envs)]
    avg_returns_history = []
    if do_plot:
        plt.ion()
        fig, (ax_ret, ax_loss) = plt.subplots(2, 1, figsize=(8, 6), sharex=False)
        lines = []
        plot_per_env = bool(cfg.get('PLOT_PER_ENV', True))
        colors = plt.cm.get_cmap('tab10')
        if plot_per_env:
            for i in range(num_envs):
                ln, = ax_ret.plot([], [], '-o', markersize=2, color=colors(i % 10), label=f'env{i}')
                lines.append(ln)
        ax_ret.set_xlabel('Episode (per env)')
        ax_ret.set_ylabel('Return')
        ax_ret.set_title('Per-environment returns')

        ln_ma, = ax_ret.plot([], [], '-k', lw=2, label='avg_return')
        ax_ret.legend()

        ln_loss, = ax_loss.plot([], [], '-r', lw=1.5, label='loss')
        ax_loss.set_xlabel('Update step')
        ax_loss.set_ylabel('Loss')
        ax_loss.set_title('Training loss')
        ax_loss.legend()

    lr_adapt = bool(cfg.get('LR_ADAPT', False))
    lr_factor = float(cfg.get('LR_FACTOR', 0.5))
    lr_patience = int(cfg.get('LR_PATIENCE', 8))
    lr_min = float(cfg.get('LR_MIN', 1e-6))
    lr_wait = 0
    lr_best = -1e9
    lr_adapt_up = bool(cfg.get('LR_ADAPT_UP', False))
    lr_up_factor = float(cfg.get('LR_UP_FACTOR', 1.2))
    lr_max_cfg = cfg.get('LR_MAX', None)
    lr_max = float(lr_max_cfg) if lr_max_cfg is not None else float(initial_lr)

    def collect_episodes(num_episodes, start_env: int = 0):
        """Collect exactly num_episodes episodes across the vector of envs using batched policy inference.

        Returns: batch_states, batch_actions, batch_returns, batch_lens, returns_by_env (dict of lists), batch_episode_returns, comp_totals
        """
        nenv = len(envs)
        states_buf = [[] for _ in range(nenv)]
        actions_buf = [[] for _ in range(nenv)]
        rewards_buf = [[] for _ in range(nenv)]
        obs = [env.reset() for env in envs]
        episodes_collected = 0
        results = [] 

        next_env = int(start_env) % nenv
        comp_keys = None
        comp_totals = {}
        while episodes_collected < num_episodes:
            env_idx = next_env % nenv
            done = False
            ep_states = []
            ep_actions = []
            ep_rewards = []

            while not done:
                o = obs[env_idx].astype(np.float32)
                obs_batch = np.expand_dims(o, axis=0)
                mus_tf, rev_logits_tf = policy(obs_batch)
                mus = mus_tf.numpy()[0]
                rev_logit = float(rev_logits_tf.numpy()[0, 0])
                stds = np.exp(log_std.numpy())
                a_cont = np.random.normal(mus, stds)

                rev_prob = 1.0 / (1.0 + np.exp(-rev_logit))
                reverse = np.random.rand() < rev_prob
                throttle = float(np.clip(a_cont[0], -1, 1))
                steer = float(np.clip(a_cont[1], -1, 1))
                action = (throttle, steer, bool(reverse))

                next_obs, reward, done, info = envs[env_idx].step(action)
                rcomps = None
                try:
                    rcomps = info.get('reward_components', None)
                except Exception:
                    rcomps = None
                if rcomps is not None and comp_keys is None:
                    comp_keys = list(rcomps.keys())

                ep_rewards.append((reward, rcomps))
                ep_states.append(obs[env_idx])
                ep_actions.append((a_cont, reverse))
                obs[env_idx] = next_obs

            scalar_rewards = [r for (r, comps) in ep_rewards]
            ep_return = float(np.sum(scalar_rewards))
            returns = discount_rewards(scalar_rewards, cfg.get('GAMMA', 0.99))
            comp_sums = {}
            if comp_keys is not None:
                for k in comp_keys:
                    comp_sums[k] = float(np.sum([comps.get(k, 0.0) if comps is not None else 0.0 for (_, comps) in ep_rewards]))
                    comp_totals[k] = comp_totals.get(k, 0.0) + comp_sums[k]

            results.append((ep_states, ep_actions, returns, len(scalar_rewards), env_idx, ep_return, comp_sums))
            episodes_collected += 1

            obs[env_idx] = envs[env_idx].reset()
            next_env += 1

        # aggregate
        batch_states = []
        batch_actions = []
        batch_returns = []
        batch_lens = []
        returns_by_env = {i: [] for i in range(nenv)}
        batch_episode_returns = []
        for (s, a, r, l, env_idx, ep_ret, comp_sums) in results:
            batch_states.extend(s)
            batch_actions.extend(a)
            batch_returns.extend(r)
            batch_lens.append(l)
            returns_by_env[env_idx].append(ep_ret)
            batch_episode_returns.append(ep_ret)

        return batch_states, batch_actions, batch_returns, batch_lens, returns_by_env, batch_episode_returns, comp_totals

    for episode in range(cfg.get('MAX_EPISODES', 500)):
        # collect BATCH_EPISODES episodes across the vector of envs
        start_env = episode % num_envs
        batch_states, batch_actions, batch_returns, batch_lens, returns_by_env, batch_episode_returns, comp_totals = collect_episodes(cfg.get('BATCH_EPISODES', 4), start_env=start_env)

        # standardize returns
        returns = np.array(batch_returns, dtype=np.float32)

        states = np.array(batch_states, dtype=np.float32)
        actions_cont = np.array([a for (a, r) in batch_actions], dtype=np.float32)
        rev_actions = np.array([1.0 if r else 0.0 for (a, r) in batch_actions], dtype=np.float32)

        if len(batch_states) == 0:
            print("Warning: no data collected for this batch, skipping update")
            continue
        values_pred = value_net(states).numpy().reshape(-1)
        # returns is the discounted reward-to-go per timestep
        advantages = returns - values_pred
        # standardize advantages for stability (guard against zero std)
        adv_mean = float(np.mean(advantages))
        adv_std = float(np.std(advantages))
        if adv_std < 1e-8:
            adv_std = 1.0
        advantages = (advantages - adv_mean) / adv_std

        # train value network (MSE toward returns)
        with tf.GradientTape() as vtape:
            v_preds = tf.squeeze(value_net(states), axis=1)
            v_loss = tf.reduce_mean(tf.square(v_preds - returns))
        v_grads = vtape.gradient(v_loss, value_net.trainable_variables)
        # pair grads with variables and filter out None grads to preserve correct mapping
        v_gv = [(g, v) for g, v in zip(v_grads, value_net.trainable_variables) if g is not None]
        if v_gv:
            v_grads_filtered, v_vars_filtered = zip(*v_gv)
            v_grads_filtered = list(v_grads_filtered)
            # compute value-gradient norm for diagnostics
            try:
                v_grad_norm = float(tf.linalg.global_norm(v_grads_filtered).numpy()) if v_grads_filtered else float('nan')
            except Exception:
                v_grad_norm = float('nan')
            # optionally clip value gradients as well
            v_clip = cfg.get('GRAD_NORM_CLIP', None)
            if v_clip and v_clip > 0:
                v_grads_filtered, _ = tf.clip_by_global_norm(v_grads_filtered, float(v_clip))
            value_optimizer.apply_gradients(zip(v_grads_filtered, v_vars_filtered))
        else:
            v_grad_norm = float('nan')

        # one gradient step for policy using advantages
        with tf.GradientTape() as tape:
            mus_tf, rev_logits_tf = policy(states)
            stds = tf.exp(log_std)
            # continuous actions log-probs (diagonal gaussian)
            var = stds ** 2
            log_probs_cont = -0.5 * tf.reduce_sum(((actions_cont - mus_tf) ** 2) / var + tf.math.log(2 * np.pi * var), axis=1)

            # discrete reverse: log-prob under Bernoulli
            rev_logits_tf = tf.squeeze(rev_logits_tf, axis=1)
            log_probs_rev = -tf.nn.sigmoid_cross_entropy_with_logits(labels=rev_actions, logits=rev_logits_tf)

            log_probs = log_probs_cont + log_probs_rev
            loss = -tf.reduce_mean(log_probs * advantages)
            # optional entropy bonus for continuous actions (diagonal Gaussian)
            ent_coef = float(cfg.get('ENTROPY_COEF', 0.0))
            if ent_coef and ent_coef > 0.0:
                # entropy per dim for Gaussian: 0.5 * (1 + log(2*pi)) + log(std)
                # normalize entropy by batch size so it's comparable to the mean policy loss
                entropy_per_dim = 0.5 * (1.0 + tf.math.log(2.0 * np.pi)) + tf.math.log(stds)
                # sum across action dims, then normalize by batch size
                bs = tf.cast(tf.shape(states)[0], tf.float32)
                entropy = tf.reduce_sum(entropy_per_dim) / (bs + 1e-12)
                # subtract entropy bonus (we maximize entropy)
                loss = loss - ent_coef * entropy

        vars_list = policy.trainable_variables + [log_std]
        grads = tape.gradient(loss, vars_list)
        # pair grads with variables to avoid misalignment when some grads are None
        gv = [(g, v) for g, v in zip(grads, vars_list) if g is not None]
        grads_filtered = [g for g, _ in gv]
        vars_filtered = [v for _, v in gv]
        try:
            gnorm = float(tf.linalg.global_norm(grads_filtered).numpy()) if grads_filtered else 0.0
        except Exception:
            gnorm = float('nan')
        grad_norms.append(gnorm)
        std_val = float(tf.exp(log_std).numpy().mean())
        std_history.append(std_val)
        # optional gradient clipping
        clip_val = cfg.get('GRAD_NORM_CLIP', None)
        # skip applying grads if nan or extremely large
        if np.isnan(gnorm) or gnorm > 1e6:
            print(f"Skipping gradient step due to invalid grad norm: {gnorm}")
        else:
            if clip_val and clip_val > 0 and grads_filtered:
                clipped_grads, _ = tf.clip_by_global_norm(grads_filtered, float(clip_val))
                optimizer.apply_gradients(zip(clipped_grads, vars_filtered))
            else:
                optimizer.apply_gradients(zip(grads_filtered, vars_filtered))

        loss_val = float(loss.numpy())
        losses.append(loss_val)
        v_loss_val = float(v_loss.numpy()) if 'v_loss' in locals() else float('nan')
        value_losses.append(v_loss_val)

        # Diagnostics CSV 
        try:
            raw_adv = returns - values_pred if 'values_pred' in locals() and len(returns) == len(values_pred) else None
            if raw_adv is not None and len(raw_adv) > 0:
                adv_min = float(np.min(raw_adv))
                adv_max = float(np.max(raw_adv))
            else:
                adv_min = adv_max = float('nan')

            # return/batch stats
            if len(batch_episode_returns) > 0:
                ret_mean = float(np.mean(batch_episode_returns))
                ret_std = float(np.std(batch_episode_returns))
                ret_min = float(np.min(batch_episode_returns))
                ret_max = float(np.max(batch_episode_returns))
            else:
                ret_mean = ret_std = ret_min = ret_max = float('nan')

            diag_path = os.path.join(cfg.get('SAVE_DIR', 'models'), 'training_diagnostics.csv')
            write_header = not os.path.exists(diag_path)
            row = [
                int(episode),
                int(time.time()),
                ret_mean,
                ret_std,
                ret_min,
                ret_max,
                float(adv_mean) if 'adv_mean' in locals() else float('nan'),
                float(adv_std) if 'adv_std' in locals() else float('nan'),
                adv_min,
                adv_max,
                loss_val,
                v_loss_val,
                float(gnorm) if 'gnorm' in locals() else float('nan'),
                float(v_grad_norm) if 'v_grad_norm' in locals() else float('nan'),
                std_val,
                float(cur_lr) if 'cur_lr' in locals() else float(lr_var.numpy())
            ]
            
            comp_keys_sorted = sorted(list(comp_totals.keys())) if comp_totals else []
            for k in comp_keys_sorted:
                row.append(float(comp_totals.get(k, float('nan'))))
 
            os.makedirs(os.path.dirname(diag_path), exist_ok=True)
            with open(diag_path, 'a', newline='') as cf:
                writer = csv.writer(cf)
                if write_header:
                    base_header = ['update', 'timestamp', 'ret_mean', 'ret_std', 'ret_min', 'ret_max', 'adv_mean', 'adv_std', 'adv_min', 'adv_max', 'loss', 'v_loss', 'policy_grad_norm', 'value_grad_norm', 'mean_std', 'lr']
                    if comp_totals:
                        for k in comp_keys_sorted:
                            base_header.append(f'comp_{k}')
                    writer.writerow(base_header)
                writer.writerow(row)
        except Exception:

            pass

        # update per-env return histories and plot lines (returns_by_env contains undiscounted episode returns per env)
        for env_idx, rlist in returns_by_env.items():
            if rlist:
                returns_history_by_env[env_idx].extend(rlist)
                if do_plot and cfg.get('PLOT_PER_ENV', True):
                    # only update per-env lines when plotting them
                    try:
                        lines[env_idx].set_data(range(len(returns_history_by_env[env_idx])), returns_history_by_env[env_idx])
                    except Exception:
                        pass

        # compute and append average episode return for this update (for global trend)
        if len(batch_episode_returns) > 0:
            avg_returns_history.append(float(np.mean(batch_episode_returns)))
        else:
            avg_returns_history.append(0.0)
        if do_plot:
            ln_ma.set_data(range(len(avg_returns_history)), avg_returns_history)
            # update legend labels to show per-env episode counts
            if cfg.get('PLOT_PER_ENV', True):
                for i, ln in enumerate(lines):
                    ln.set_label(f'env{i} (n={len(returns_history_by_env[i])})')
            ax_ret.legend()

        # redraw plot
        if do_plot:
            # update loss plot
            ln_loss.set_data(range(len(losses)), losses)
            ax_loss.relim()
            ax_loss.autoscale_view()

            # update returns plot axes
            for a in (ax_ret,):
                a.relim()
                a.autoscale_view()
            plt.draw()
            plt.pause(0.001)

        # compute average episode return across episodes collected this update
        if len(batch_episode_returns) > 0:
            avg_ep_return = float(np.mean(batch_episode_returns))
        else:
            avg_ep_return = 0.0
        cur_lr = float(lr_var.numpy())
        print(f"Episode {episode}: loss={loss_val:.4f} v_loss={v_loss_val:.4f} avg_len={np.mean(batch_lens):.1f} avg_return={avg_ep_return:.2f} grad_norm={gnorm:.4f} mean_std={std_val:.4f} lr={cur_lr:.2e}")
        # print reward-component totals for visibility (can indicate dominating negative components)
        if comp_totals:
            try:
                print('  comp_totals:', {k: float(v) for k, v in comp_totals.items()})
            except Exception:
                pass

        ep_return = avg_ep_return
        # save best model (and log_std) at the end of training if improved
        if ep_return > best_return:
            best_return = ep_return
            best_path = os.path.join(cfg.get('SAVE_DIR', 'models'), f'policy_best.keras')
            try:
                policy.save(best_path)
                print(f"Saved improved policy to {best_path} (return={ep_return:.2f})")
            except Exception as e:
                print(f"Warning: failed to save best policy to {best_path}: {e}")
            # save log_std as numpy
            try:
                np.save(os.path.join(cfg.get('SAVE_DIR', 'models'), 'log_std.npy'), log_std.numpy())
            except Exception as e:
                print(f"Warning: failed to save log_std: {e}")
        # adaptive LR: reduce when avg return hasn't improved for lr_patience updates
        if lr_adapt:
            if avg_ep_return > lr_best + 1e-8:
                # performance improved
                lr_best = avg_ep_return
                lr_wait = 0
                # optionally increase LR on improvement (bounded by lr_max)
                if lr_adapt_up:
                    try:
                        cur = float(lr_var.numpy())
                        new_lr = min(cur * lr_up_factor, lr_max)
                        if new_lr > cur + 1e-12:
                            lr_var.assign(new_lr)
                            print(f"Adaptive LR: increasing learning rate to {new_lr:.2e} due to improvement")
                    except Exception:
                        pass
            else:
                lr_wait += 1
            if lr_wait >= lr_patience:
                new_lr = max(lr_var.numpy() * lr_factor, lr_min)
                if new_lr < float(lr_var.numpy()) - 1e-12:
                    lr_var.assign(new_lr)
                    print(f"Adaptive LR: reducing learning rate to {new_lr:.2e} after {lr_wait} stagnant updates")
                lr_wait = 0

        if episode % 50 == 0:
            ep_path = os.path.join(cfg.get('SAVE_DIR', 'models'), f'policy_ep{episode}.keras')
            try:
                policy.save(ep_path)
                print(f"Saved periodic policy to {ep_path}")
            except Exception as e:
                print(f"Warning: failed to save periodic policy to {ep_path}: {e}")

    # final plot save
    if do_plot:
        try:
            plt.ioff()
            fig.tight_layout()
            fig.savefig(os.path.join(cfg.get('SAVE_DIR', 'models'), 'training_plots.png'))
        except Exception:
            pass


if __name__ == '__main__':
    import sys

    # allow toggling plotting from the command line
    cfg = TRAINER_CONFIG.copy()
    if '--no-plot' in sys.argv:
        cfg['PLOT'] = False
    if '--plot' in sys.argv:
        cfg['PLOT'] = True
    # preserve render toggle as well
    if '--render' in sys.argv:
        cfg['RENDER'] = True

    print(f"Starting training (PLOT={cfg.get('PLOT', False)}, RENDER={cfg.get('RENDER', False)})")
    train(cfg)
