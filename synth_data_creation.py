import numpy as np
import pandas as pd
import random


def create_sequence(type: str|None = None) -> pd.DataFrame:

    length = random.randint(10, 40) if type is not None else random.randint(10, 100)
    wall_dist = random.randint(150, 300)
    noise_sd = np.random.uniform(0, 2)
    noise_1 = np.random.normal(0, 1 + noise_sd, length)
    noise_2 = np.random.normal(0, 1 + noise_sd, length)

    # Wave left
    if type == "w_left":
        T = length - 1
        start_pos = (20, 60)
        end_pos = (-20, 60)
        sen_r = (5, 0)
        sen_l = (-5, 0)

        positions = np.array([(start_pos[0] + (end_pos[0] - start_pos[0]) * t/T, start_pos[1]) for t in range(T+1)])
        dist_r = np.linalg.norm(positions - np.array([sen_r for _ in range(len(positions))]), axis=1)
        dist_l = np.linalg.norm(positions - np.array([sen_l for _ in range(len(positions))]), axis=1)

        angle_r = np.array([np.arctan(np.abs(positions[i][0] - sen_r[0])/positions[i][1]) for i in range(len(positions))])
        angle_l = np.array([np.arctan(np.abs(positions[i][0] - sen_l[0])/positions[i][1]) for i in range(len(positions))])

        dist_r[angle_r > 0.15] = wall_dist
        dist_l[angle_l > 0.15] = wall_dist

        print(f"Distances: ")
        for dl, dr in zip(dist_l, dist_r):
            print(f"L: {dl}     R: {dr}")

    # Wave right
    elif type == "w_right":
        pass

    # Push
    elif type == "push":
        pass


    # Idle
    else:
        wall = np.array([wall_dist for _ in range(length)])
        sensor_readings = {}

        sensor_readings["sensor_1"] = pd.Series(wall + noise_1)
        sensor_readings["sensor_2"] = pd.Series(wall + noise_2)

        return pd.DataFrame(sensor_readings)



print(create_sequence("w_left"))