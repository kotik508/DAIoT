import numpy as np
import pandas as pd
import random


def create_sequence(type: str|None = None) -> pd.DataFrame:

    sensor_readings = {}
    length = random.randint(10, 40) if type is not None else random.randint(10, 100)
    wall_dist = random.randint(150, 300)
    noise_sd = np.random.uniform(0, 2)
    noise_1 = np.random.normal(0, 1 + noise_sd, length)
    noise_2 = np.random.normal(0, 1 + noise_sd, length)

    # Idle
    if type is None:
        wall = np.array([wall_dist for _ in range(length)])

        sensor_readings["sensor_l"] = pd.Series(wall + noise_1)
        sensor_readings["sensor_r"] = pd.Series(wall + noise_2)

        return pd.DataFrame(sensor_readings)

    T = length
    x_start = random.uniform(15, 25)
    y_start = random.uniform(40, 70)
    start_pos = (x_start, y_start)
    end_pos = (-x_start, y_start)
    sen_r = (5, 0)
    sen_l = (-5, 0)

    # Push
    if type == "push":
        start_pos = (5 - x_start, y_start)
        y_end = random.uniform(y_start/4, y_start/2)
        end_pos = (5 - x_start, y_end)
        T  = T // 2

        positions = np.array([(start_pos[0], 
                               start_pos[1] + (end_pos[1] - start_pos[1]) * (T-abs(t))/T)
                               for t in range(T, -(T + 1 if length % 2 == 1 else T), -1)
                            ])

    # Wave left
    elif type == "w_left":
        positions = np.array([(start_pos[0] + (end_pos[0] - start_pos[0]) * t/T, start_pos[1]) for t in range(T)])

    # Wave right
    elif type == "w_right":
        start_pos[0] *= -1
        end_pos[0] *= -1

        positions = np.array([(start_pos[0] + (end_pos[0] - start_pos[0]) * t/T, start_pos[1]) for t in range(T)])

    else:
        raise ValueError

    # Compute distances from sensors
    dist_r = np.linalg.norm(positions - np.array([sen_r for _ in range(len(positions))]), axis=1)
    dist_l = np.linalg.norm(positions - np.array([sen_l for _ in range(len(positions))]), axis=1)

    # Compute angle from sensor
    angle_r = np.array([np.arctan(np.abs(positions[i][0] - sen_r[0])/positions[i][1])
                        for i in range(len(positions))])
    angle_l = np.array([np.arctan(np.abs(positions[i][0] - sen_l[0])/positions[i][1])
                        for i in range(len(positions))])

    # Use computed distance if object is in effective range otherwise background value
    dist_r[angle_r > 0.15] = wall_dist
    dist_l[angle_l > 0.15] = wall_dist

    sensor_readings["sensor_l"] = pd.Series(dist_r + noise_1)
    sensor_readings["sensor_r"] = pd.Series(dist_l + noise_2)

    return pd.DataFrame(sensor_readings)


def data_generator(w_left_amount: int|None = None, w_right_amount: int|None = None,
                   push_amount: int|None = None, fail_rate: float|None = None) -> None:

    gen_data = pd.DataFrame()
    gestures = {
        "w_left": [10, w_left_amount],
        "w_right": [0, w_right_amount],
        "push": [20, push_amount],
    }

    # Create a list of possible options for generation
    choices = [None] + [
        gesture for gesture, amount in gestures.items()
        if amount[1] is not None
    ]

    last_idle = False

    while any(
        amount < limit
        for amount, limit in gestures.values()
        if isinstance(limit, int)
        ):

        # Generate idle state
        if not last_idle:
            type = choices[0]

        # Generate a hand gesture
        else:
            # Retrieve ratio of missing generated sequences for each gesture
            ratios = np.array([(amount[1]-amount[0])/amount[1] 
                               for amount in gestures.values() if amount[1] is not None])

            # Normalize the vector to get probabilities
            if not all(ratios == 0):
                probs = ratios/ratios.sum()
            else:
                probs = 1/len(ratios)

            type = np.random.choice(choices[1:], p=probs)
        
        pd.concat([gen_data, create_sequence(type)], axis=1)
        last_idle = 1 - last_idle

        if last_idle == False:
            return

data_generator(push_amount=30, w_left_amount=20)