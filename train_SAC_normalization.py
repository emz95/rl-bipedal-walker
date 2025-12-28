import os
import time
import numpy as np
from PIL import Image
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback

class TimeLogCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TimeLogCallback, self).__init__(verbose)
        self.start_time = None

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        print(f"SAC Parallel Training started at: {time.ctime(self.start_time)}")

    def _on_step(self) -> bool:
        return True

    def _on_training_end(self) -> None:
        total_duration = time.time() - self.start_time
        print("\n" + "="*30)
        print("SAC Training Complete!")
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
            for _ in range(500):
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, _, _ = self.eval_env.step(action)
                frame = self.eval_env.render()
                frames.append(Image.fromarray(frame))
            
            path = os.path.join(self.save_path, f"step_{self.num_timesteps}.gif")
            frames[0].save(path, save_all=True, append_images=frames[1:], duration=33, loop=0)
            print(f"Saved Progress GIF: {path}")
        return True

def train():
    run_name = "SAC_Normalized_Parallel"
    num_cpu = 8 
    
    log_dir = f"./logs/{run_name}"
    model_dir = f"./models/{run_name}"
    gif_dir = f"./gifs/{run_name}"
    os.makedirs(model_dir, exist_ok=True)

    train_env = make_vec_env("BipedalWalker-v3", n_envs=num_cpu, vec_env_cls=SubprocVecEnv)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)

    eval_env = make_vec_env("BipedalWalker-v3", n_envs=1, vec_env_cls=SubprocVecEnv, env_kwargs={'render_mode': 'rgb_array'})
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)

    model = SAC(
        "MlpPolicy", 
        train_env, 
        verbose=1, 
        tensorboard_log=log_dir,
        device="cpu",
        buffer_size=300000,
        learning_starts=10000,
        batch_size=256,
        tau=0.02,
        gamma=0.98,
        train_freq=64,
        gradient_steps=64,
        ent_coef='auto',
    )

    time_cb = TimeLogCallback()
    gif_cb = GifRecorderCallback(eval_env, render_freq=100000, save_path=gif_dir)
    best_model_cb = EvalCallback(
        eval_env, 
        best_model_save_path=f"{model_dir}/best_model",
        log_path=log_dir, 
        eval_freq=max(10000 // num_cpu, 1),
        deterministic=True
    )

    print(f"Starting SAC Training...")
    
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