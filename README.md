# Simple Hand Gesture Recognition – DAIoT

A proof-of-concept embedded machine learning system for touchless hand gesture recognition using two ultrasonic distance sensors and an ESP32 microcontroller. The project was developed for the **Developing the Artificial Intelligence of Things (DAIoT) 2026–2027** course at the University of Helsinki.

The system performs feature extraction and classification directly on the microcontroller, without requiring an external server or an internet connection.

## Recognized gestures

- `idle` – no gesture
- `wave_left` – hand movement to the left
- `wave_right` – hand movement to the right
- `push` – hand movement towards the sensors

## Hardware

The prototype uses an ESP32-DevKit-V1 and two HC-SR04 ultrasonic distance sensors. Development and testing were carried out in the Wokwi simulator using PlatformIO and the Arduino framework.

The sensors are triggered alternately at 30 ms intervals to reduce ultrasonic interference. Each sensor therefore has a nominal sampling period of 60 ms (approximately 16.67 Hz).


## Project pipeline

![Project diagram](Project_diagram.png)

### Sensing and machine learning pipeline

The classification pipeline uses sliding windows of 30 measurements per sensor with a stride of 10 measurements. Each window represents approximately 1.8 seconds of data, and a new prediction is produced approximately every 0.6 seconds under nominal sampling conditions.

The feature vector captures statistical properties, temporal dynamics and relationships between the two sensor signals. Feature extraction and scaling are implemented in Python for model training and reproduced in C++ for on-device inference.

### Model training and optimization

The training pipeline uses synthetic distance sequences representing the three gestures and idle periods. The sequences include variations in gesture duration, background distance, noise and relative timing between the sensors.

A larger teacher multilayer perceptron (MLP) is trained first. Knowledge distillation is then used to transfer its learned behavior to a smaller student model suitable for embedded deployment. Optuna is used to tune the distillation hyperparameters.

| Model | Architecture |
| --- | --- |
| Teacher | 37 → 256 → 512 → 1024 → 512 → 256 → 4 |
| Student | 37 → 8 → 4 |

Both models use ReLU activation in their hidden layers. The student model contains just 340 trainable parameters, requiring approximately 1.33 KiB of storage for its 32-bit floating-point weights and biases. This figure does not include feature extraction buffers or other firmware memory requirements. Quantization was explored but was not used in the final implementation, as the distilled student model was already sufficiently small. Inference is implemented in C++ using the student model's floating-point parameters.

## Running the project

### Requirements

- Python with NumPy, pandas, SciPy, scikit-learn, PyTorch and Optuna
- PlatformIO with the ESP32 Arduino framework
- Wokwi and Wokwi CLI for simulation and scenario-based testing

### Model training

Set up the Python environment and install the required packages.

```bash
python -m pip install -r requirements.txt
```

The training entry point is `src/train.py`:

```bash
python src/train.py
```

### Embedded firmware

Open the directory containing `platformio.ini` as a PlatformIO project and build the firmware:

```bash
pio run
```

Run the compiled firmware in Wokwi using the project's simulation configuration. YAML scenarios can be used to dynamically change the simulated sensor distances and test individual gestures through Wokwi CLI. Observe the predicted gestures in the serial output.

```bash
wokwi-cli <project-directory> --scenario scenarios/<scenario-file>.yaml
```

## Limitations

The prototype was developed and evaluated using synthetic data and simulation. Although gesture recognition was demonstrated in simulated scenarios, performance on physical hardware and real-world gestures has not yet been established. Practical limitations include ultrasonic interference, environmental noise, differences in hand geometry and movement, and discrepancies between simulated and actual sensor readings.

Future work would include collecting real sensor data, evaluating accuracy and latency on physical hardware, and improving robustness to different users and environments.

## Author

Adam Kotík

Developing the Artificial Intelligence of Things, 2026–2027
