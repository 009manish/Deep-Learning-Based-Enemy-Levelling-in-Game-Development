import numpy as np
import pandas as pd

np.random.seed(42)

def generate_sample():
    accuracy = np.round(np.random.uniform(0.1, 0.95), 2)
    reaction_time = np.round(np.random.uniform(0.15, 1.2), 2)
    damage_taken = np.random.randint(20, 800)
    damage_dealt = np.random.randint(50, 1000)
    win_rate = np.round(np.random.uniform(0, 1), 2)
    survival_time = np.random.randint(30, 600)

    # Skill scoring logic
    score = (
        accuracy * 2
        + (1 - reaction_time)
        + (damage_dealt / 1000)
        + win_rate * 2
        + (survival_time / 600)
        - (damage_taken / 1000)
    )

    if score < 2.5:
        skill = 0
    elif score < 4:
        skill = 1
    else:
        skill = 2

    return [accuracy, reaction_time, damage_taken,
            damage_dealt, win_rate, survival_time, skill]


data = [generate_sample() for _ in range(1000)]

columns = [
    "accuracy",
    "reaction_time",
    "damage_taken",
    "damage_dealt",
    "win_rate",
    "survival_time",
    "skill_class"
]

df = pd.DataFrame(data, columns=columns)
df.to_csv("enemy_leveling_dataset.csv", index=False)

print("Dataset created successfully!")
print(df.head())