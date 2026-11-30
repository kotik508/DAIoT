import yaml
import pandas as pd
from synth_data_creation import data_generator

def generate_scenario(sequence, filename="wokwi/scenarios/push.yaml", gesture: str = "push"):
    steps = []

    start = [
            {
                "set-control": {
                    "part-id": "ultrasonic1",
                    "name": "distance",
                    "value": 220
                }
            },
            {
                "set-control": {
                    "part-id": "ultrasonic2",
                    "name": "distance",
                    "value": 220
                }
            },
            {"delay": "600ms"}
    ]
    steps.extend(start)

    for _, row in sequence.iterrows():
        steps.extend([
            {
                "set-control": {
                    "part-id": "ultrasonic1",
                    "name": "distance",
                    "value": round(float(row["sensor_l"]), 2)
                }
            },
            {"delay": "30ms"},
            {
                "set-control": {
                    "part-id": "ultrasonic2",
                    "name": "distance",
                    "value": round(float(row["sensor_r"]), 2)
                }
            },
            {"delay": "30ms"}
        ])

    steps.extend([
            {
                "set-control": {
                    "part-id": "ultrasonic1",
                    "name": "distance",
                    "value": 220
                }
            },
            {"delay": "30ms"},
            {
                "set-control": {
                    "part-id": "ultrasonic2",
                    "name": "distance",
                    "value": 220
                }
            },
            {"delay": "30ms"}
    ])

    scenario = {
        "name": f"Synthetic {gesture} gesture",
        "version": 1,
        "steps": steps
    }

    with open(filename, "w") as f:
        yaml.safe_dump(scenario, f, sort_keys=False)

if __name__ == "__main__":
    for gesture in ["push", "w_right", "w_left"]:

        arg = {f"{gesture}_amount": 2}
        data_generator(f"{gesture}_test.csv", **arg)

        sequence = pd.read_csv(f"data/{gesture}_test.csv")
        print(f"Expected gesture: {gesture}")
        print(sequence.tail(32)["label"].value_counts())
        generate_scenario(sequence[-32:].reset_index(drop=True), f"wokwi/scenarios/{gesture}.yaml", gesture)