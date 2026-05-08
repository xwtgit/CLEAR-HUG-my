import os
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat
from tqdm import tqdm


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

    # 这里放 HeartLang 里的 csv 划分文件
    meta_path = "/data3/xwt/paper/HeartLang/datasets/dataset_preprocess/CPSC2018"

    # 这里放 HeartLang 里的原始 .mat 数据
    dataset_path = "/data3/xwt/paper/HeartLang/datasets/ecg_datasets/cpsc2018"

    # 最终保存到 CLEAR-HUG 项目里，方便后续微调直接读取
    save_path = "/data3/xwt/paper/CLEAR-HUG/datasets/ecg_datasets/CPSC2018/data"

    os.makedirs(save_path, exist_ok=True)

    for data_type in data_types:
        file_path = os.path.join(meta_path, f"icbeb_{data_type}.csv")
        print(f"Reading split file: {file_path}")

        df = pd.read_csv(file_path)

        stacked_ecg_data = []
        stacked_label_data = []

        for idx, row in tqdm(
            df.iterrows(), total=len(df), desc=f"Processing {data_type} data"
        ):
            data_path = os.path.join(dataset_path, row["filename"] + ".mat")

            if not os.path.exists(data_path):
                raise FileNotFoundError(f"Cannot find ECG mat file: {data_path}")

            mat = loadmat(data_path)

            if "ECG" in mat:
                ecg_data = mat["ECG"][0][0][2]
            else:
                valid_keys = [k for k in mat.keys() if not k.startswith("__")]
                if len(valid_keys) == 0:
                    raise KeyError(f"No valid ECG key found in {data_path}")
                ecg_data = mat[valid_keys[0]]

            # 只保留前 2500 个采样点
            ecg_data = ecg_data[:, 0:2500]

            # padding 到 5000
            ecg_data = np.pad(
                ecg_data,
                ((0, 0), (0, 2500)),
                mode="constant",
                constant_values=0,
            )

            # 归一化到 [-3, 3]
            normalized_ecg = normalize_data(ecg_data, new_min=-3, new_max=3)

            label = row[7:].values

            stacked_ecg_data.append(normalized_ecg)
            stacked_label_data.append(label)

        stacked_ecg_data = np.array(stacked_ecg_data)
        stacked_label_data = np.array(stacked_label_data)

        # 从 500Hz 重采样到 100Hz
        resample_ecg_data = resample_signals(stacked_ecg_data, 500, 100)

        print(f"{data_type} data shape:", resample_ecg_data.shape)
        print(f"{data_type} label shape:", stacked_label_data.shape)

        data_save_file = os.path.join(save_path, f"{data_type}_data.npy")
        label_save_file = os.path.join(save_path, f"{data_type}_labels.npy")

        np.save(data_save_file, resample_ecg_data)
        np.save(label_save_file, stacked_label_data)

        print(f"Saved data to: {data_save_file}")
        print(f"Saved labels to: {label_save_file}")

    print("CPSC2018 preprocessing finished.")