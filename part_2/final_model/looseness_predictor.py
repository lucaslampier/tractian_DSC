from pydantic import BaseModel, Field, DirectoryPath, FilePath
from typing import List
import pandas as pd
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from scipy.signal import butter, filtfilt
from scipy.stats import skew


class Wave(BaseModel):
    time: List[float] = Field(..., description="Time points of the wave")
    signal: List[float] = Field(..., description="Signal values")

class DataLoader(BaseModel):
    data_path: DirectoryPath = Field(..., description="Path of teh directory with the .csv vibration files")
    metadata_path: FilePath = Field(..., description="Path of of the .csv vibration metadata files")

    def load_data_with_metadata(self)->pd.DataFrame:
        """
        Load the csv vibration files with the labels and direction defined 
        in the metadata for training purposes
        
        Outputs:
        pd.Dataframe
        """
        loaded_data = {
        "t": [],
        "h": [],
        "v": [],
        "a": [],
        "label": []
        }
        metadata = pd.read_csv(self.metadata_path)
        metadata = metadata.set_index("sample_id")
        for sid in metadata.index:
            xyz_maping = metadata.loc[sid, "orientation"]
            xyz_maping = json.loads(xyz_maping.replace("'", "\""))
            h_axis = "x" if xyz_maping["axisX"] == "horizontal" else ("y" if xyz_maping["axisY"] == "horizontal" else "z")
            v_axis = "x" if xyz_maping["axisX"] == "vertical" else ("y" if xyz_maping["axisY"] == "vertical" else "z")
            a_axis = "x" if xyz_maping["axisX"] == "axial" else ("y" if xyz_maping["axisY"] == "axial" else "z")            

            data = pd.read_csv(os.path.join(self.data_path,f"{sid}.csv"),skiprows=1,header=None, names=['t', 'x', 'y', 'z'])

            loaded_data["t"].append(data["t"].values)
            loaded_data["h"].append(data[h_axis].values)
            loaded_data["v"].append(data[v_axis].values)
            loaded_data["a"].append(data[a_axis].values)
            loaded_data["label"].append(metadata.loc[sid, "condition"])
        loaded_data = pd.DataFrame(loaded_data)        
        return loaded_data
    

class LoosenessModel:
    def __init__(self):
        """
        Class that train, and save and load the model, predict 
        """
        self.model = None
        # features from the exploration analysis
    
    def get_fft(self,
        signal: np.array, fs: float, nfft: int = None, 
            apply_hanning: bool = False
        ) -> tuple[np.array, np.array]:
        """
        Apply the fourrier transform with a Hanning window and zero padding
        if specified.
        
        Inputs:
        signal (np.array): The input signal to be transformed.
        fs (float): The sampling frequency of the signal.
        nfft (int): The number of points to use in the FFT. 
            If None, it will be set to the length of the signal.
        apply_hanning (bool): Whether to apply a Hanning window to the signal.
        
        Outputs:
        freqs (np.array): The frequency values of the FFT.
        fft_mag (np.array): The magnitude values of the FFT.
        """
        signal -= np.mean(signal)
        if apply_hanning:
            signal = signal * np.hanning(len(signal))
        if (nfft is None):
            nfft = len(signal)
        elif (nfft < len(signal)):
            nfft = len(signal)

        fft_mag = np.abs(np.fft.rfft(signal, n=nfft))
        freqs = np.fft.rfftfreq(nfft, d=1/fs)
        return (freqs, fft_mag)

    # Features_definition
    def extract_features(self,
        h:np.array,v:np.array,a:np.array, fs:float
        )->pd.DataFrame:
        # Z-score normalization
        h = (h - np.mean(h)) / np.std(h)
        v = (v - np.mean(v)) / np.std(v)
        a = (a - np.mean(a)) / np.std(a)
        freqs, fft_mag_h = self.get_fft(h, fs, apply_hanning=True)
        freqs, fft_mag_v = self.get_fft(v, fs, apply_hanning=True)
        freqs, fft_mag_a = self.get_fft(a, fs, apply_hanning=True)

        feats = {
            "std_h":[np.std(np.diff(fft_mag_h[np.where((freqs<500))]))],
            "skew_h": [skew(fft_mag_h[np.where((freqs<500))])],
            "std_v": [np.std(np.diff(fft_mag_v[np.where((freqs<500))]))],
            "skew_v": [skew(fft_mag_v[np.where((freqs<500))])],
            "std_a": [np.std(np.diff(fft_mag_a[np.where((freqs<500))]))],
            "skew_a": [skew(fft_mag_a[np.where((freqs<500))])],
        }
        return pd.DataFrame(feats)

    def fit(self, traindataloader:DataLoader, plot_features:bool = False):
        """
        Fit the model given the train dataloader. 
        
        traindataloader (DataLoader): DataLoader with the training data.
        plot_features (bool) = Plot features using TSNE
        """
        df_train_data = traindataloader.load_data_with_metadata()
        FS =4000
        features = df_train_data.apply(   
            lambda row: self.extract_features(row["h"], row["v"], row["a"], FS),
            axis=1
        )

        y = np.zeros(len(df_train_data))
        y[df_train_data["label"]=="structural_looseness"] = 1

        
        df_features = pd.concat(features.tolist(), ignore_index=True)
        
        self.model = RandomForestClassifier(
            max_depth = 10,
            max_features = "sqrt",
            n_estimators = 31
        )
        
        X_train, X_test, y_train, y_test = train_test_split(
            df_features,
            y,
            test_size=0.25,
            stratify=y
        )

        self.model.fit(X_train, y_train)
        y_pred = self.model.predict(X_test)
        self.model.fit(df_features, y)

        print(classification_report(y_test, y_pred))

        if plot_features:
            # Initialize and configure t-SNE
            # Common practice is to reduce dimensions to 2 for plotting
            # Fit and transform the data
            tsne = TSNE(n_components=2)
            X_tsne = tsne.fit_transform(df_features)

            # Visualize the result
            df_train_data["label"].unique()

            plt.figure(figsize=(8, 6))
            plt.scatter(
                X_tsne[df_train_data["label"]=="healthy", 0],
                X_tsne[df_train_data["label"]=="healthy", 1],
                label = "healthy"
            )
            plt.scatter(
                X_tsne[df_train_data["label"]=="structural_looseness", 0],
                X_tsne[df_train_data["label"]=="structural_looseness", 1],
                label = "structural_looseness"
            )
            plt.legend()

            plt.title("t-SNE visualization of the features")
            plt.xlabel("t-SNE component 1")
            plt.ylabel("t-SNE component 2")
            plt.show()
    
    def predict(self, wave_hor: Wave, wave_ver: Wave, wave_axi: Wave) -> bool:
        """
        Predicts the presence of structural looseness based on horizontal,
        vertical, and axial wave data.
        Args:
        wave_hor (Wave): Horizontal wave data
        wave_ver (Wave): Vertical wave data
        wave_axi (Wave): Axial wave data
        Returns:
        bool: True if looseness is detected, False otherwise
        """
        in_df = pd.DataFrame({
            "h":[wave_hor.signal],
            "v":[wave_ver.signal],
            "a":[wave_axi.signal]
        })

        FS =4000
        features = in_df.apply(   
            lambda row: self.extract_features(row["h"], row["v"], row["a"], FS),
            axis=1
        )
        
        df_features = pd.concat(features.tolist(), ignore_index=True)

        pred = self.model.predict(df_features)
        return True if pred[0] >= 0.5 else False

    def score(self, wave_hor: Wave, wave_ver: Wave, wave_axi: Wave) -> float:
        """
        Computes a confidence score (between 0 and 1) representing the
        likelihood of structural looseness. This is optional.
        Args:
        wave_hor (Wave): Horizontal wave data
        wave_ver (Wave): Vertical wave data
        wave_axi (Wave): Axial wave data
        Returns:
        float: score (0 = no looseness, 1 = high confidence of looseness)
        """
        """
        Predicts the presence of structural looseness based on horizontal,
        vertical, and axial wave data.
        Args:
        wave_hor (Wave): Horizontal wave data
        wave_ver (Wave): Vertical wave data
        wave_axi (Wave): Axial wave data
        Returns:
        bool: True if looseness is detected, False otherwise
        """
        in_df = pd.DataFrame({
            "h":[wave_hor.signal],
            "v":[wave_ver.signal],
            "a":[wave_axi.signal]
        })

        FS =4000
        features = in_df.apply(   
            lambda row: self.extract_features(row["h"], row["v"], row["a"], FS),
            axis=1
        )
        
        df_features = pd.concat(features.tolist(), ignore_index=True)

        pred = self.model.predict_proba(df_features)
        return pred[0][-1]

def resample_signal(x, fs, order=4, cutoff_ratio=0.45):
    """
    Decimate a signal by a factor of 2 using a Butterworth anti-aliasing filter.

    Parameters
    ----------
    x : array-like
        Input signal
    fs : float
        Original sampling frequency (Hz)
    order : int
        Butterworth filter order
    cutoff_ratio : float
        Cutoff frequency as a fraction of the NEW Nyquist frequency
        (0.45 is a safe default)

    Returns
    -------
    x_dec : ndarray
        Decimated signal
    fs_new : float
        New sampling frequency (fs / 2)
    """

    fs_new = fs / 2
    nyquist_new = fs_new / 2

    cutoff_hz = cutoff_ratio * nyquist_new

    # Normalized cutoff for butter()
    Wn = cutoff_hz / (fs / 2)

    # Design low-pass Butterworth filter
    b, a = butter(order, Wn, btype='low')

    # Zero-phase filtering to avoid phase distortion
    x_filt = filtfilt(b, a, x)

    # Keep only even samples
    x_dec = x_filt[::2]

    return x_dec

def test_model():
    trainDataLoader = DataLoader(
        data_path="part_2/data/train_data",
        metadata_path="part_2/data/train_metadata.csv"
    )
    test_filepath = "part_2/data/test_data"
    test_metadata = "part_2/data/test_metadata.csv"

    looseness_model = LoosenessModel()
    looseness_model.fit(trainDataLoader, plot_features=True)

    output = {
        "sample_id":[],
        "y_predict":[],
        "score":[]
    }

    test_metadata = pd.read_csv(test_metadata)
    test_metadata = test_metadata.set_index("sample_id")
    for sid in test_metadata.index:
        xyz_maping = test_metadata.loc[sid, "orientation"]
        xyz_maping = json.loads(xyz_maping.replace("'", "\""))
        h_axis = "x" if xyz_maping["axisX"] == "horizontal" else ("y" if xyz_maping["axisY"] == "horizontal" else "z")
        v_axis = "x" if xyz_maping["axisX"] == "vertical" else ("y" if xyz_maping["axisY"] == "vertical" else "z")
        a_axis = "x" if xyz_maping["axisX"] == "axial" else ("y" if xyz_maping["axisY"] == "axial" else "z")            

        data = pd.read_csv(os.path.join(test_filepath,f"{sid}.csv"),skiprows=1,header=None, names=['t', 'x', 'y', 'z'])

        # The test data is longer than the trainin data and has double the sampling frequency
        FS = 4000
        orig_fs = 1/np.median(np.diff(data["t"].values))

        resampled_h = resample_signal(
            data[h_axis].values,
            orig_fs)
        resampled_v = resample_signal(
            data[v_axis].values,
            orig_fs)
        resampled_a = resample_signal(
            data[a_axis].values,
            orig_fs)
        resampled_t = data["t"].values[::2]
        
        if len(resampled_t) < 2048:
            print(sid, "signal shorter than expected")
            continue
        
        y_predicts = []
        y_scores = []
        for i in range(2048, len(data["t"]), 1024):
            wave_hor = Wave(time=resampled_t[i-2048:i], signal=resampled_h[i-2048:i])
            wave_ver = Wave(time=resampled_t[i-2048:i], signal=resampled_v[i-2048:i])
            wave_axi = Wave(time=resampled_t[i-2048:i], signal=resampled_a[i-2048:i])
            if len(wave_hor.signal) <2048:
                continue
            y_pred = looseness_model.predict(
                wave_hor=wave_hor,
                wave_ver=wave_ver,
                wave_axi=wave_axi
            )
            y_score = looseness_model.score(
                wave_hor=wave_hor,
                wave_ver=wave_ver,
                wave_axi=wave_axi
            )
            y_predicts.append(y_pred)
            y_scores.append(y_score)

        output["sample_id"].append(sid)
        output["y_predict"].append(np.median(y_predicts))
        output["score"].append(np.median(y_scores))
    
    output = pd.DataFrame(output)

    print(output)

   

if __name__ == "__main__":
    test_model()


            