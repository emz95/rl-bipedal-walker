import os
import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.env_util import make_vec_env
from imageio import get_writer

def generate_video(model_name="SAC_Normalized_Parallel", 
                   model_type="best_model",
                   output_path=None,
                   max_episodes=1,
                   max_steps_per_episode=2000,
                   fps=30):
    
    if model_type == "best_model":
        model_path = f"./models/{model_name}/best_model/best_model.zip"
    else:
        model_path = f"./models/{model_name}/final_model.zip"
    
    model_dir = f"./models/{model_name}"
    norm_path = os.path.join(model_dir, "vec_normalize.pkl")
    
    if output_path is None:
        output_path = f"./videos/{model_name}_{model_type}.mp4"
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Generating Video: {model_name}")
    print(f"{'='*60}")
    print(f"Model path: {model_path}")
    print(f"Output path: {output_path}")
    print(f"Max episodes: {max_episodes}")
    print(f"Max steps per episode: {max_steps_per_episode}")
    print(f"FPS: {fps}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    eval_env = DummyVecEnv([lambda: gym.make("BipedalWalker-v3", render_mode='rgb_array')])
    
    if os.path.exists(norm_path):
        print(f"Loading normalization from: {norm_path}")
        eval_env = VecNormalize.load(norm_path, eval_env)
        eval_env.training = False
        eval_env.norm_reward = False
    else:
        print(f"Warning: Normalization file not found at {norm_path}")
    
    model = SAC.load(model_path, env=eval_env, device="cpu")
    
    all_frames = []
    episode_rewards = []
    
    for episode in range(max_episodes):
        print(f"\nRecording episode {episode + 1}/{max_episodes}...")
        obs = eval_env.reset()
        episode_frames = []
        episode_reward = 0
        done = False
        step_count = 0
        
        while not done and step_count < max_steps_per_episode:
            action, _ = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = eval_env.step(action)
            done = dones[0] if isinstance(dones, (list, np.ndarray)) else dones
            episode_reward += rewards[0] if isinstance(rewards, (list, np.ndarray)) else rewards
            frame = eval_env.render()
            if frame is not None:
                episode_frames.append(frame)
            
            step_count += 1
            
            if step_count % 100 == 0:
                print(f"  Step {step_count}, Reward: {episode_reward:.2f}")
        
        all_frames.extend(episode_frames)
        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1} complete: {step_count} steps, Total reward: {episode_reward:.2f}")
    
    print(f"\nSaving video with {len(all_frames)} frames to {output_path}...")
    with get_writer(output_path, fps=fps) as writer:
        for frame in all_frames:
            writer.append_data(frame)
    
    print(f"\n✓ Video saved successfully!")
    print(f"  Total frames: {len(all_frames)}")
    print(f"  Total episodes: {len(episode_rewards)}")
    print(f"  Average reward: {np.mean(episode_rewards):.2f}")
    print(f"  Video duration: {len(all_frames) / fps:.2f} seconds")
    
    eval_env.close()
    return output_path

if __name__ == "__main__":
    generate_video(
        model_name="SAC_Normalized_Parallel",
        model_type="best_model",
        max_episodes=1,
        max_steps_per_episode=2000,
        fps=30
    )

