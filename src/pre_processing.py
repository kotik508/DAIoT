import pandas as pd
import numpy as np
from scipy.signal import correlate, correlation_lags
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from modules.sensor_dataset import SensorDataset
import pickle
import joblib
import json
import torch
import os
import sys
import logging
from typing import List, Tuple

logger = logging.getLogger(__name__)

def pre_process(data_path: str, save_path: str | None = None, window_size: int = 30, 
                stride: int = 10, label_threshold: float = 0.25, verbose: int = 1,
                train_test_ratio: Tuple[float] = (0.7, 0.2, 0.1),
                scaler_param_path: str = "modules/") -> pd.DataFrame:

    def create_windows(
        data: pd.DataFrame, window: int = 30, stride: int = 10        
    ) -> List[pd.DataFrame]:

        windows = []

        for start in range(0, data.shape[0] - window - 1, stride):
            end = start + window

            w = data.iloc[start:end].copy()
            if w.shape[0] == 30:
                windows.append(w)

        return windows

    def label_gestures(windows: List[pd.DataFrame], threshold: float = 0.25):

        window_labels = list()

        for window in windows:
            labels = window["label"].to_numpy()
            n = len(labels)

            boundaries = np.where(labels[1:] != labels[:-1])[0] + 1
            boundaries = np.concatenate(([0], boundaries, [n]))
            gestures = []

            for start, end in zip(boundaries[:-1], boundaries[1:]):

                gesture_label = labels[start]
                
                if gesture_label == "idle":
                    continue

                gestures.append({
                    "label": gesture_label,
                    "start": start,
                    "end": end,
                    "length": end - start,
                    "proportion": (end - start)/n,
                    "complete": start > 0 and end < n
                })

            full_gestures = [gesture for gesture in gestures if gesture["complete"]]

            label = "idle"

            # If there is a full gesture get the most recent one
            if full_gestures:
                label = full_gestures[-1]["label"]

            # If there is no full gesture get the one with biggest proportion if it is over threshold
            elif gestures:
                best_gesture = max(gestures, key=lambda g: (g["length"], g["start"]))
                if best_gesture["proportion"] >= threshold:
                    label = best_gesture["label"]

            window_labels.append((window, label))

        return window_labels


    def extract_features(window: pd.DataFrame, label: str, window_id: int):

        n = window.shape[0]
        left_s = window["sensor_l"]
        right_s = window["sensor_r"]

        def get_mean_cross_rate(sensor: pd.Series):
            mean = sensor.mean()
            crosses = 0

            for behind, ahead in zip(sensor[:-1], sensor[1:]):
                if (behind < mean <= ahead) or (behind > mean >= ahead):
                    crosses += 1
            return crosses/(n-1)

        def get_velocity(sensor: pd.Series, absolute: bool = False):
            vel = np.diff(sensor.to_numpy()) / 0.06
            if not absolute:
                return np.mean(vel), min(vel), max(vel)
            else:
                return np.mean(np.abs(vel))

        def get_corr_features(left_s: pd.Series, right_s: pd.Series, max_lag: int = 10):
            left = left_s.values - left_s.values.mean()
            right = right_s.values - right_s.values.mean()

            corr = correlate(left, right, mode="full")
            lags = correlation_lags(len(left), len(right), mode="full")

            mask = np.abs(lags) <= max_lag
            denom = np.linalg.norm(left) * np.linalg.norm(right)

            if denom <= 1e-8:
                return 0.0, 0.0

            norm_corr = corr[mask] / denom

            return lags[mask][np.argmax(corr[mask])], max(norm_corr)

        def get_freq_features(signal: pd.Series):
            
            fs = 1/0.06
            signal = signal - signal.values.mean()

            fft = np.fft.rfft(signal)
            freqs = np.fft.rfftfreq(n, d=1/fs)

            freqs = freqs[1:]
            power = np.abs(fft[1:]) ** 2

            if power.sum() <= 1e-8:
                return 0.0, 0.0

            dom_freq = freqs[np.argmax(power)]
            spec_cent = np.sum(freqs * power) / power.sum()

            return dom_freq, spec_cent


        metrics = dict()
        metadata = dict()

        # Statistical features
        metrics["l_mean"] = left_s.mean()
        metrics["r_mean"] = right_s.mean()
        metrics["l_sd"] = np.sqrt(left_s.var())
        metrics["r_sd"] = np.sqrt(right_s.var())
        metrics["l_max"] = left_s.max()
        metrics["r_max"] = right_s.max()
        metrics["l_min"] = left_s.min()
        metrics["r_min"] = right_s.min()
        metrics["l_range"] = metrics["l_max"] - metrics["l_min"]
        metrics["r_range"] = metrics["r_max"] - metrics["r_min"]
        metrics["l_median"] = left_s.quantile(0.5)
        metrics["r_median"] = right_s.quantile(0.5)
        metrics["l_IQR"] = left_s.quantile(0.75) - left_s.quantile(0.25)
        metrics["r_IQR"] = right_s.quantile(0.75) - right_s.quantile(0.25)
        metrics["l_skew"] = left_s.skew()
        metrics["r_skew"] = right_s.skew()
        metrics["l_osc"] = get_mean_cross_rate(left_s)
        metrics["r_osc"] = get_mean_cross_rate(right_s)

        # Temporal features
        metrics["l_min_pos"] = np.argmin(left_s.to_numpy())/(n-1)
        metrics["r_min_pos"] = np.argmin(right_s.to_numpy())/(n-1)
        metrics["l_vel_mean"], metrics["l_max_app_vel"], metrics["l_max_ret_vel"] = get_velocity(left_s)
        metrics["r_vel_mean"], metrics["r_max_app_vel"], metrics["r_max_ret_vel"] = get_velocity(right_s)
        metrics["l_vel_abs_mean"] = get_velocity(left_s, True)
        metrics["r_vel_abs_mean"] = get_velocity(right_s, True)

        # Inter-sensor features
        metrics["min_time_diff"] = (window.loc[left_s.idxmin(), "time"] - window.loc[right_s.idxmin(), "time"]) * 0.06 - 0.03
        metrics["mean_abs_diff"] = np.mean(np.abs(left_s.values - right_s.values))
        corr = left_s.corr(right_s)
        metrics["corr"] = corr if np.isfinite(corr) else 0.0
        metrics["cross_corr_lag"], metrics["cross_corr_max"] = get_corr_features(left_s=left_s, right_s=right_s)

        # Frequency-domain features
        metrics["l_dom_freq"], metrics["l_spec_cent"] = get_freq_features(left_s)
        metrics["r_dom_freq"], metrics["r_spec_cent"] = get_freq_features(right_s)

        metrics["label"] = label

        # Metadata
        metadata["start_time"] = window["time"].min()
        metadata["end_time"] = window["time"].max()

        return (window_id, metrics, metadata)


    log_lvl = logging.NOTSET
    if verbose == 0:
        log_lvl = logging.INFO
    elif verbose == -1:
        log_lvl = logging.ERROR

    logging.basicConfig(level=log_lvl)


    if os.path.isfile(data_path):
        data = pd.read_csv(data_path)
        logger.info("Loaded dataset successfully.")
    else:
        logger.error(f"Path given in 'data_path' is not valid.")
        return -1
    
    windows = create_windows(data, window=window_size, stride=stride)
    logger.info(f"Created {len(windows)} windows.")

    windows = label_gestures(windows=windows, threshold=label_threshold)
    logger.info(f"Labeled windows")

    logger.info(f"Extracting features...")
    featured_data = [extract_features(window, label, window_id) for window_id, (window, label) in enumerate(windows)]
    logger.info(f"Feature engineering done.")

    train_size, val_size, test_size = train_test_ratio
    if sum(train_test_ratio) != 0:
        logger.warning(f"Provided train/test split ratio does not equal 1, using 70/30")
        train_size, val_size, test_size = 0.7, 0.2, 0.1

    train, test = train_test_split(featured_data, train_size=train_size)
    val, test = train_test_split(test, test_size=test_size/(test_size+val_size))

    train_dataset = SensorDataset(train)
    val_dataset = SensorDataset(val)
    test_dataset = SensorDataset(test)
    logger.info(f"Split data")

    scaler = MinMaxScaler()
    train_dataset.data = torch.as_tensor(scaler.fit_transform(train_dataset.data), dtype=torch.float32)
    val_dataset.data = torch.as_tensor(scaler.transform(val_dataset.data), dtype=torch.float32)
    test_dataset.data = torch.as_tensor(scaler.fit_transform(test_dataset.data), dtype=torch.float32)
    logger.info("Scaled features")

    # Save scaler parameters
    joblib.dump(scaler, os.path.join(os.path.dirname(__file__), scaler_param_path, "scaler.joblib"))

    scaling_params = {
        "features": train_dataset.features,
        "scale": scaler.scale_.tolist(),
        "offset": scaler.min_.tolist(),
    }

    with open(os.path.join(os.path.dirname(__file__), scaler_param_path, "scaling_params.json"), "w") as f:
        json.dump(scaling_params, f, indent=4)

    logger.info("Saved scaler params")
    logger.info("All pre-processing steps are done!")

    if save_path:
        with (open(os.path.join(save_path, "train.pkl"), "wb") as f,
              open(os.path.join(save_path, "validation.pkl"), "wb") as vf,
              open(os.path.join(save_path, "test.pkl"), "wb") as tf):
            pickle.dump(train_dataset, f)
            pickle.dump(val_dataset, vf)
            pickle.dump(test_dataset, tf)
            
        logger.info(f"Saved datasets to {os.path.abspath(save_path)}")

    return train_dataset, val_dataset, test_dataset


if __name__ == '__main__':
    logging.basicConfig(level=logging.NOTSET)
    args = sys.argv[1:]
    if len(args) < 1:
        logger.error("No 'data_path' provided")
    else:
        data_path = args[0]
        if len(args) == 2:
            save_path = args[1]
            pre_process(data_path=data_path, save_path=save_path)
        else:
            pre_process(data_path=data_path)