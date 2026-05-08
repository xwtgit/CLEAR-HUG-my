import os
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat
from scipy.signal import butter, filtfilt
from tqdm import tqdm


def bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")

    filtered_data = np.zeros_like(data)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            filtered_data[i, j, :] = filtfilt(b, a, data[i, j, :])

    return filtered_data


def resample_signals(signals, original_fs, target_fs):
    batch_size, num_leads, _ = signals.shape
    num_original_samples = signals.shape[2]
    num_target_samples = int(num_original_samples * (target_fs / original_fs))

    resampled_signals = np.zeros((batch_size, num_leads, num_target_samples))

    for b in range(batch_size):
        for i in range(num_leads):
            resampled_signals[b, i, :] = signal.resample(
                signals[b, i, :], num_target_samples
            )

    return resampled_signals


def normalize_data(data, new_min=-3, new_max=3):
    min_val = np.min(data)
    max_val = np.max(data)

    if max_val == min_val:
        return np.zeros_like(data)

    normalized_data = (new_max - new_min) * (data - min_val) / (
        max_val - min_val
    ) + new_min

    return normalized_data


if __name__ == "__main__":
    data_types = ["train", "val", "test"]

    # HeartLang 里的 CSN split csv
    meta_path = "/data3/xwt/paper/HeartLang/datasets/dataset_preprocess/CSN"

    # HeartLang 里的 CSN 原始 mat 数据
    dataset_path = "/data3/xwt/paper/HeartLang/datasets/ecg_datasets/a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0"

    # 保存到 CLEAR-HUG 项目里
    save_path = "/data3/xwt/paper/CLEAR-HUG/datasets/ecg_datasets/CSN/data"

    os.makedirs(save_path, exist_ok=True)

    for data_type in data_types:
        file_path = os.path.join(meta_path, f"chapman_{data_type}.csv")
        print(f"Reading split file: {file_path}")

        df = pd.read_csv(file_path)

        stacked_ecg_data = []
        stacked_label_data = []

        for idx, row in tqdm(
            df.iterrows(), total=len(df), desc=f"Processing {data_type} data"
        ):
            ecg_relative_path = row["ecg_path"].replace("/chapman", "").lstrip("/")
            data_path = os.path.join(dataset_path, ecg_relative_path)

            if not os.path.exists(data_path):
                raise FileNotFoundError(f"Cannot find ECG mat file: {data_path}")

            mat = loadmat(data_path)

            if "val" not in mat:
                raise KeyError(f"'val' key not found in {data_path}. Keys: {mat.keys()}")

            ecg_data = mat["val"].astype(np.float32)

            # 归一化到 [-3, 3]
            normalized_ecg = normalize_data(ecg_data, new_min=-3, new_max=3)

            label = row[3:].values

            stacked_ecg_data.append(normalized_ecg)
            stacked_label_data.append(label)

        stacked_ecg_data = np.array(stacked_ecg_data)
        stacked_label_data = np.array(stacked_label_data)

        # 500Hz -> 100Hz
        resample_ecg_data = resample_signals(stacked_ecg_data, 500, 100)

        # 带通滤波
        bandpass_ecg_data = bandpass_filter(resample_ecg_data, 0.67, 40, 100)

        print(f"{data_type} data shape:", bandpass_ecg_data.shape)
        print(f"{data_type} label shape:", stacked_label_data.shape)

        data_save_file = os.path.join(save_path, f"{data_type}_data.npy")
        label_save_file = os.path.join(save_path, f"{data_type}_labels.npy")

        np.save(data_save_file, bandpass_ecg_data)
        np.save(label_save_file, stacked_label_data)

        print(f"Saved data to: {data_save_file}")
        print(f"Saved labels to: {label_save_file}")

    print("CSN preprocessing finished.")