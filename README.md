# super-mario-bros-dqn-rl
Deep Q-Network (DQN) reinforcement learning agent trained to play Super Mario Bros. using PyTorch, Stable-Baselines3, and a custom CNN feature extractor.
# Super Mario Bros. — Deep Q-Learning (DQN) Agent

A Deep Reinforcement Learning agent built with **PyTorch**, **Gymnasium**, and **Stable-Baselines3** that learns to play *Super Mario Bros.* (World 1-1) directly from raw pixel inputs using a custom Convolutional Neural Network (CNN).

## Overview
- **Algorithm:** Deep Q-Network (DQN) with experience replay and a frozen target network.
- **Custom Architecture (`MarioCNN`):** 3 convolutional layers followed by a 512-unit fully connected layer (based on DeepMind's Nature DQN architecture).
- **Environment Preprocessing:**
  - Simplified action space (`SIMPLE_MOVEMENT` — 7 actions)
  - Frame skipping (`skip=4`)
  - Grayscale conversion & resizing (`84 × 84`)
  - 4-frame stacking to capture motion (`84 × 84 × 4`)
  - Reward scaling (`r / 15`)
- **Parallel Training:** Uses `SubprocVecEnv` across 8 parallel environments for faster experience collection over 6,000,000 timesteps.

## Tech Stack
- Python 3.13+
- PyTorch
- Stable-Baselines3
- Gymnasium / `gym-super-mario-bros` / `nes-py`
- OpenCV, Matplotlib, TensorBoard

## Quick Start
1. **Install dependencies:**
   ```bash
   pip install "gym-super-mario-bros>=9.1" "nes-py>=9.0" "gymnasium>=1.4" "stable-baselines3>=2.9" torch opencv-python moviepy matplotlib tensorboard tqdm rich
   ```
2. **Run the notebook:**
   Open `mario_dqn.ipynb` in Jupyter or Google Colab to preprocess the environment, train the agent, or load a saved checkpoint for evaluation and video recording.
