import yaml
from synth_data_creation import create_sequence

def generate_scenario(sequence, filename="wokwi/scenarios/push.yaml"):
    steps = []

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

    scenario = {
        "name": "Synthetic push gesture",
        "version": 1,
        "steps": steps
    }

    with open(filename, "w") as f:
        yaml.safe_dump(scenario, f, sort_keys=False)

if __name__ == "__main__":
    sequence = create_sequence("push", 220)
    generate_scenario(sequence)