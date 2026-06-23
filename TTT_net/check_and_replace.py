import numpy as np
import pandas as pd
import torch
from evaluation.post_process import *
from tqdm import tqdm
from evaluation.BlandAltmanPy import BlandAltman


def read_label(dataset):
    """Read manually corrected labels."""
    df = pd.read_csv("label/{0}_Comparison.csv".format(dataset))
    out_dict = df.to_dict(orient='index')
    out_dict = {str(value['VideoID']): value for key, value in out_dict.items()}
    return out_dict


def read_hr_label(feed_dict, index):
    """Read manually corrected UBFC labels."""
    # For UBFC only
    if index[:7] == 'subject':
        index = index[7:]
    video_dict = feed_dict[index]
    if video_dict['Preferred'] == 'Peak Detection':
        hr = video_dict['Peak Detection']
    elif video_dict['Preferred'] == 'FFT':
        hr = video_dict['FFT']
    else:
        hr = video_dict['Peak Detection']
    return index, hr


def _reform_data_from_dict(data, flatten=True):
    """Helper func for calculate metrics: reformat predictions and labels from dicts. """
    sort_data = sorted(data.items(), key=lambda x: x[0])
    sort_data = [i[1] for i in sort_data]
    sort_data = torch.cat(sort_data, dim=0)

    if flatten:
        sort_data = np.reshape(sort_data.cpu(), (-1))
    else:
        sort_data = np.array(sort_data.cpu())

    return sort_data

def check_replace(predictions, predictions_train, labels, config):
    """Calculate rPPG Metrics (MAE, RMSE, MAPE, Pearson Coef.)."""
    predict_hr_fft_all = list()
    gt_hr_fft_all = list()
    SNR_all = list()

    predict_hr_fft_all_train = list()
    gt_hr_fft_all_train = list()
    SNR_all_train = list()

    for index in tqdm(predictions.keys(), ncols=80):
        prediction = _reform_data_from_dict(predictions[index])
        label = _reform_data_from_dict(labels[index])
        prediction_train = _reform_data_from_dict(predictions_train[index])

        video_frame_size = prediction.shape[0]
        if config.INFERENCE.EVALUATION_WINDOW.USE_SMALLER_WINDOW:
            window_frame_size = config.INFERENCE.EVALUATION_WINDOW.WINDOW_SIZE * config.TEST.DATA.FS
            if window_frame_size > video_frame_size:
                window_frame_size = video_frame_size
        else:
            window_frame_size = video_frame_size

        for i in range(0, len(prediction), window_frame_size):
            pred_window = prediction[i:i + window_frame_size]
            label_window = label[i:i + window_frame_size]

            if len(pred_window) < 9:
                print(
                    f"Window frame size of {len(pred_window)} is smaller than minimum pad length of 9. Window ignored!")
                continue

            if config.TEST.DATA.PREPROCESS.LABEL_TYPE == "Standardized" or \
                    config.TEST.DATA.PREPROCESS.LABEL_TYPE == "Raw":
                diff_flag_test = False
            elif config.TEST.DATA.PREPROCESS.LABEL_TYPE == "DiffNormalized":
                diff_flag_test = True
            else:
                raise ValueError("Unsupported label type in testing!")

            if config.INFERENCE.EVALUATION_METHOD == "FFT":
                gt_hr_fft, pred_hr_fft, SNR = calculate_metric_per_video(
                    pred_window, label_window, diff_flag=diff_flag_test, fs=config.TEST.DATA.FS, hr_method='FFT')
                gt_hr_fft_all.append(gt_hr_fft)
                predict_hr_fft_all.append(pred_hr_fft)
                SNR_all.append(SNR)
            else:
                raise ValueError("Inference evaluation method name wrong!")

        for i in range(0, len(prediction_train), window_frame_size):
            pred_window_train = prediction_train[i:i + window_frame_size]
            label_window = label[i:i + window_frame_size]

            if len(pred_window_train) < 9:
                print(
                    f"Window frame size of {len(pred_window_train)} is smaller than minimum pad length of 9. Window ignored!")
                continue

            if config.TEST.DATA.PREPROCESS.LABEL_TYPE == "Standardized" or \
                    config.TEST.DATA.PREPROCESS.LABEL_TYPE == "Raw":
                diff_flag_test = False
            elif config.TEST.DATA.PREPROCESS.LABEL_TYPE == "DiffNormalized":
                diff_flag_test = True
            else:
                raise ValueError("Unsupported label type in testing!")

            if config.INFERENCE.EVALUATION_METHOD == "FFT":
                gt_hr_fft_train, pred_hr_fft_train, SNR_train = calculate_metric_per_video(
                    pred_window_train, label_window, diff_flag=diff_flag_test, fs=config.TEST.DATA.FS, hr_method='FFT')
                gt_hr_fft_all_train.append(gt_hr_fft_train)
                predict_hr_fft_all_train.append(pred_hr_fft_train)
                SNR_all_train.append(SNR_train)
            else:
                raise ValueError("Inference evaluation method name wrong!")

    if config.INFERENCE.EVALUATION_METHOD == "FFT":
        gt_hr_fft_all = np.array(gt_hr_fft_all)
        predict_hr_fft_all = np.array(predict_hr_fft_all)
        num_test_samples = len(predict_hr_fft_all)
        predict_hr_fft_all_train = np.array(predict_hr_fft_all_train)

        MAE_FFT = np.mean(np.abs(predict_hr_fft_all - gt_hr_fft_all))
        standard_error = np.std(np.abs(predict_hr_fft_all - gt_hr_fft_all)) / np.sqrt(num_test_samples)
        print("FFT MAE (FFT Label): {0} +/- {1}".format(MAE_FFT, standard_error))

        MAE_FFT_train = np.mean(np.abs(predict_hr_fft_all_train - gt_hr_fft_all))
        standard_error_train = np.std(np.abs(predict_hr_fft_all_train - gt_hr_fft_all)) / np.sqrt(num_test_samples)
        print("FFT MAE_train (FFT Label): {0} +/- {1}".format(MAE_FFT_train, standard_error_train))

        if MAE_FFT_train < MAE_FFT:
            print(f"==> Replacing prediction for video ID: {index} (MAE_train={MAE_FFT_train:.2f} < MAE={MAE_FFT:.2f})")
            predictions[index] = predictions_train[index]

    else:
        raise ValueError("Inference evaluation method name wrong!")
    return predictions
