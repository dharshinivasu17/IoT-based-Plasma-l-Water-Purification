import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
import pandas as pd


#  Load processed dataset
print("Loading cleaned dataset...")
df = pd.read_csv("../data/processed/cleaned_dataset.csv")

features = df.drop("efficiency", axis=1).values
efficiency_values = df["efficiency"].values


#  Custom Environment
class WastewaterEnv(gym.Env):

    def __init__(self):
        super(WastewaterEnv, self).__init__()

        self.data = features
        self.efficiency = efficiency_values
        self.index = 0

        self.observation_space = spaces.Box(
            low=0, high=1, shape=(features.shape[1],), dtype=np.float32
        )

        self.action_space = spaces.Discrete(4)

    # ✅ FIXED reset()
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.index = 0
        return self.data[self.index].astype(np.float32), {}

    # ✅ FIXED step()
    def step(self, action):

        state = self.data[self.index]
        efficiency = self.efficiency[self.index]

        # Reward logic
        if action == 1 or action == 3:
            reward = efficiency
        else:
            reward = efficiency - 0.1

        self.index += 1

        done = self.index >= len(self.data)

        if not done:
            next_state = self.data[self.index].astype(np.float32)
        else:
            next_state = state.astype(np.float32)

        # ✅ gymnasium requires 5 values
        terminated = done
        truncated = False

        return next_state, float(reward), terminated, truncated, {}


#  Create environment
env = WastewaterEnv()

print("🚀 Training PPO agent...")

#  Initialize PPO
model = PPO("MlpPolicy", env, verbose=1)

#  Train
model.learn(total_timesteps=10000)

#  Save model
model.save("../results/ppo_model")

print("\n✅ PPO Training Completed!")
print("📁 Model saved to results/ppo_model")


#  Test agent
print("\n🔍 Testing PPO Agent...")

state, _ = env.reset()

for _ in range(5):
    action, _ = model.predict(state)
    state, reward, done, _, _ = env.step(action)

    print(f"Action: {action}, Reward: {reward}")

    if done:
        break