import os
import time
import numpy as np
import gymnasium as gym
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

class TiltPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty_weight=1.5):
        super().__init__(env)
        self.penalty_weight = penalty_weight

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        hull_angle = obs[0]
        reward -= self.penalty_weight * (hull_angle ** 2)
        return obs, reward, terminated, truncated, info

def make_custom_env(**kwargs):
    env = gym.make("BipedalWalker-v3", **kwargs)
    return TiltPenaltyWrapper(env, penalty_weight=1.5)

class TimeLogCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TimeLogCallback, self).__init__(verbose)
        self.start_time = None

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        print(f"Parallel Training started at: {time.ctime(self.start_time)}")

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        total_duration = time.time() - self.start_time
        print("\n" + "="*30)
        print("Training Complete!")
        print(f"Total Time: {total_duration/60:.2f} minutes")
        print("="*30)

class GifRecorderCallback(BaseCallback):
    def __init__(self, eval_env, render_freq, save_path):
        super().__init__()
        self.eval_env = eval_env
        self.render_freq = render_freq
        self.save_path = save_path
        os.makedirs(save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.render_freq < self.model.n_envs:
            frames = []
            obs = self.eval_env.reset()
            for _ in range(800):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, _, _ = self.eval_env.step(action)
                frame = self.eval_env.render()
                frames.append(Image.fromarray(frame))
            
            path = os.path.join(self.save_path, f"step_{self.num_timesteps}.gif")
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=33, loop=0)
            print(f"Saved Progress GIF: {path}")
        return True

def train():
    run_name = "PPO_TiltPenalty"
    num_cpu = 8 
    
    model_dir = f"./models/{run_name}"
    gif_dir = f"./gifs/{run_name}"
    log_dir = f"./logs/{run_name}"
    os.makedirs(model_dir, exist_ok=True)

    train_env = make_vec_env(make_custom_env, n_envs=num_cpu, vec_env_cls=SubprocVecEnv)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)

    eval_env = make_vec_env(make_custom_env, n_envs=1, env_kwargs={'render_mode': 'rgb_array'})
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    model = PPO(
        "MlpPolicy", 
        train_env, 
        verbose=1, 
        tensorboard_log=log_dir,
        learning_rate=0.003,
        n_steps=2048,
        batch_size=256,
        ent_coef=0.01,
        max_grad_norm=0.5,
        device="cpu"
    )

    time_cb = TimeLogCallback()
    gif_cb = GifRecorderCallback(eval_env, render_freq=200000, save_path=gif_dir)
    best_model_cb = EvalCallback(
        eval_env, 
        best_model_save_path=f"{model_dir}/best_model",
        log_path=log_dir, 
        eval_freq=max(20000 // num_cpu, 1),
        deterministic=True
    )

    print(f"Training started. View logs: tensorboard --logdir {log_dir}")
    
    model.learn(
        total_timesteps=1000000, 
        callback=[time_cb, gif_cb, best_model_cb],
        progress_bar=True
    )

    model.save(f"{model_dir}/final_model")
    train_env.save(f"{model_dir}/vec_normalize.pkl")
    train_env.close()
    eval_env.close()

if __name__ == "__main__":
    train()