# Bipedal Walker Reinforcement Learning

A comprehensive reinforcement learning project for training and evaluating agents on the BipedalWalker-v3 environment using PPO and SAC algorithms. This project includes extensive experimentation with different techniques including normalization, hyperparameter tuning, reward shaping, and algorithm comparison.

## Project Description

This project implements and compares various reinforcement learning techniques for the BipedalWalker-v3 continuous control task. The goal is to train a bipedal robot to walk across challenging terrain using different algorithms (PPO and SAC) and training configurations. The project includes:

- **Baseline models** with different learning rates
- **Normalization techniques** for observations and rewards
- **Hyperparameter optimization** for robotics tasks
- **Reward shaping** with tilt penalty
- **Algorithm comparison** between PPO and SAC
- **Ablation study** to evaluate the impact of each technique

## Project Structure

```
bipedal-walker/
├── train_baseline.py              # Baseline PPO training script
├── train_normalization.py          # PPO with normalization
├── train_parameters.py             # PPO with hyperparameter tuning
├── train_reward.py                 # PPO with tilt penalty reward shaping
├── train_SAC_normalization.py       # SAC algorithm with normalization
├── generate_video.py               # Script to generate videos from trained models
├── ablation_study_results.csv      # Results from ablation study
│
├── models/                         # Trained model checkpoints
│   ├── PPO_Baseline/
│   ├── PPO_Baseline_Large_LR/
│   ├── PPO_Baseline_Small_LR/
│   ├── PPO_Normalized/
│   ├── PPO_Hyperparams/
│   ├── PPO_TiltPenalty/
│   ├── SAC_Normalized_Parallel/
│   └── SAC_Stable_Final/
│
├── logs/                           # TensorBoard logs for each experiment
│   └── [model_name]/
│       ├── evaluations.npz
│       └── [algorithm]_[run_id]/
│
├── gifs/                           # Training progress GIFs
│   └── [model_name]/
│       └── step_[timesteps].gif
│
├── videos/                         # Rendered videos of trained agents
│   └── [model_name]_[checkpoint].mp4
│
├── training_graphs/                # Extracted training metrics plots
│   └── [model_name]_*.png
│
└── venv/                           # Python virtual environment
```

## Key Files

### Training Scripts

- **`train_baseline.py`**: Baseline PPO implementation with learning rate 0.0005, no normalization
- **`train_normalization.py`**: PPO with VecNormalize wrapper for observation and reward normalization
- **`train_parameters.py`**: PPO with optimized hyperparameters (LR=3e-4, batch=256, net_arch=[256,256])
- **`train_reward.py`**: PPO with custom tilt penalty wrapper for reward shaping
- **`train_SAC_normalization.py`**: SAC algorithm with normalization (off-policy alternative)

### Utility Scripts

- **`generate_video.py`**: Generates MP4 videos from trained model checkpoints
- **`ablation_study_results.csv`**: Comprehensive results comparing all model variants

## Results Summary

### Best Performing Models

1. **SAC_Normalized_Parallel**: 323.86 ± 0.68 reward (127.3% improvement over baseline)
2. **PPO_Baseline_Large_LR**: 298.55 ± 2.45 reward (109.5% improvement over baseline)
3. **PPO_Baseline_Small_LR**: 171.20 ± 84.65 reward (20.2% improvement over baseline)

### Key Findings

- **SAC with normalization** achieved the best performance with 100% success rate
- **Large learning rate (0.0005)** significantly improved PPO baseline performance
- **Normalization** helped SAC but hurt PPO performance
- **Reward shaping (tilt penalty)** and **hyperparameter tuning** did not improve results

See `ablation_study_results.csv` for detailed metrics.

## Usage

### Training a Model

```bash
# Activate virtual environment
source venv/bin/activate

# Train baseline model
python train_baseline.py

# Train with normalization
python train_normalization.py

# Train with hyperparameter tuning
python train_parameters.py

# Train with reward shaping
python train_reward.py

# Train SAC model
python train_SAC_normalization.py
```

### Generating Videos

```bash
python generate_video.py
```

The script will generate a video for the SAC_Normalized_Parallel model by default. To customize, edit the function call at the bottom of `generate_video.py`.

### Viewing Training Progress

```bash
# Launch TensorBoard
tensorboard --logdir logs/

# View in browser at http://localhost:6006
```

## Dependencies

- Python 3.11+
- stable-baselines3
- gymnasium
- numpy
- PIL/Pillow
- torch
- tensorboard

## Model Configurations

| Model | Algorithm | Normalization | Learning Rate | Key Features |
|-------|-----------|---------------|---------------|--------------|
| PPO_Baseline | PPO | No | 0.0005 | Baseline reference |
| PPO_Baseline_Large_LR | PPO | No | 0.0005 | Large LR variant |
| PPO_Baseline_Small_LR | PPO | No | Lower | Small LR variant |
| PPO_Normalized | PPO | Yes | Default | Observation + reward norm |
| PPO_Hyperparams | PPO | Yes | 3e-4 | Optimized hyperparameters |
| PPO_TiltPenalty | PPO | Yes | 0.003 | Tilt penalty reward shaping |
| SAC_Normalized_Parallel | SAC | Yes | Auto | Off-policy with normalization |
| SAC_Stable_Final | SAC | Yes | Auto | Final SAC configuration |

## Training Details

- **Total timesteps**: 1,000,000 per model
- **Parallel environments**: 8 workers
- **Evaluation frequency**: Every 20,000 steps
- **Progress GIFs**: Generated every 200,000 steps
- **Best model tracking**: Automatic saving of best-performing checkpoints



