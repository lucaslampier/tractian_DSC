from pydantic import BaseModel, Field
from typing import List
import numpy as np
from scipy.signal import find_peaks

class CarpetRegion(BaseModel):
    start_hz: float = Field(..., description="Start frequency in Hz")
    end_hz: float = Field(..., description="End frequency in Hz")


class Wave(BaseModel):
    time: List[float] = Field(..., description="Time points of the wave")
    signal: List[float] = Field(..., description="Signal values")


class Model:
    def __init__(self,
            density_threshold: float = 0.1, min_carpet_width: float = 100,
            times_above_mean_threshold: float = 3.0, nfft: int = 2**13 
        ):
        """
        Model to detect carpet regions in a wave signal.
        
        density_threshold (float): Minimum density of peaks to be assigned
            as a carpet
        min_carpet_width (float): Minimum width of a carpet region in Hz.
        times_above_mean_threshold (float): Ignore peaks under this value.
        """
        self.density_threshold = density_threshold
        self.min_carpet_width = min_carpet_width
        self.times_above_mean_threshold = times_above_mean_threshold
        self.nfft = nfft
        self.total_carpet_width = 0

    def predict(self, wave: Wave) -> List[CarpetRegion]:
        """
        Predict the carpet regions in the input wave signal.
        
        wave (Wave): The input wave signal to be analyzed.
        
        Returns:
        List[CarpetRegion]: A list of detected carpet regions.
        """
        signal = np.array(wave.signal)
        time = np.array(wave.time)
        FS = 1/(np.mean(np.diff(time)))
        carpet_regions = self.find_carpets(
            signal, FS, self.times_above_mean_threshold,
            self.min_carpet_width, step=self.min_carpet_width//2
            )
        return carpet_regions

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
    
    def find_one_blocks(self, array: np.array) -> List[tuple[int,int]]:
        """
        Find contiguous blocks of 1s.

        Inputs:
        array (np.array) : 0,1's array

        Outputs:
        blocks : list of tuples
            Each tuple is (start_index, end_index), inclusive
        """
        x = np.asarray(array, dtype=int)

        if x.size == 0:
            return []

        dx = np.diff(x)

        # Start indices: 0→1 transitions
        starts = np.where(dx == 1)[0] + 1
        # End indices: 1→0 transitions
        ends = np.where(dx == -1)[0]

        # Handle edge cases
        if x[0] == 1:
            starts = np.r_[0, starts]
        if x[-1] == 1:
            ends = np.r_[ends, x.size - 1]

        return list(zip(starts, ends))

    def find_carpets(self,
            signal: np.array, FS: float, threshold_times_main: float,
            window_size: float, step: int) -> np.array:
        """
        The carpet region is defined as a region with a high number of peaks
        in the spectrum so, the logic to find these regions is as follows:
        1. Apply the Fourier transform to the input wave to get the 
        frequency spectrum.
        2. Find all the peaks in the frequency spectrum that are above
        a certain threshold.
        3. calculate the peak density in a sliding window across the 
        frequency spectrum.
        4. Identify the regions where the peak density is above a certain
        """
        freqs, fft_mag = self.get_fft(signal, FS, nfft = self.nfft, apply_hanning = True)
        peaks, _ = find_peaks(fft_mag, height=threshold_times_main*np.mean(fft_mag))
        idx_init = int(800*len(freqs)/(FS//2))  # Jump the first 800Hz
        window_size = int(window_size * len(freqs) / (FS//2))
        
        # if no peaks are found, return an empty list
        if len(peaks) == 0:
            return []

        # Calculate the peak density in a sliding window across the frequency spectrum
        peak_densities = []
        for i in range(idx_init, len(fft_mag), step):
            if i + window_size > len(fft_mag):
                break
            peak_densities.append([
                freqs[i],
                freqs[i+window_size],
                len(
                    peaks[np.where((
                        (peaks>=i) & (peaks<i+window_size))
                        )]
                    )/window_size
            ])
        peak_densities = np.asarray(peak_densities)

        is_carpet = np.zeros(len(freqs))
        # Filter the carpets according to the threshhold

        for i in range(len(peak_densities)):
            if peak_densities[i,2] > self.density_threshold:
                is_carpet[(freqs >= peak_densities[i,0]) & (freqs < peak_densities[i,1])] = 1
        
        # get the carpet blocks
        carpet_blocks = self.find_one_blocks(is_carpet)

        # transform the blocks into a CarpetRegion list and ifnore carpet regions
        # starting under 1000Hz
        carpet_regions = [
            CarpetRegion(start_hz=freqs[start],end_hz=freqs[end])
            for start, end in carpet_blocks if freqs[start] >= 1000 
        ]
        for cr in carpet_regions:
            self.total_carpet_width += cr.end_hz - cr.start_hz

        return carpet_regions
    



# Test code
def plot_carpets(data_folder):
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import os

    
    fig, axs = plt.subplots(5,3, sharex=False, sharey=False)
    fig.set_figheight(9)
    fig.set_figwidth(16)
    fig.subplots_adjust(wspace=0.1)

    for i,file_name in enumerate(os.listdir(data_folder)):
        carpet_detector = Model()

        if not file_name.endswith(".csv"):
            continue
        data = pd.read_csv(os.path.join(data_folder, file_name))
        wave = Wave(time=data["t"].tolist(), signal=data["data"].tolist())
        carpet_regions = carpet_detector.predict(wave)

        fs = 1/(np.median(np.diff(wave.time)))

        freqs, fft_mag = carpet_detector.get_fft(
            wave.signal, fs, carpet_detector.nfft, True)
        
        axs[i%5, i//5].plot(freqs, fft_mag)

        print("\n___________________\n")
        print(f"File: {file_name}")
        print(f"Carpet regions:")

        for cr in carpet_regions:
            print(f"\t - begin (Hz): {cr.start_hz:.2f}, end (Hz): {cr.end_hz:.2f}")
            begin_idx = np.where([freqs>=cr.start_hz])[1][0]
            end_idx = np.min([np.where([freqs<=cr.end_hz])[1][-1]+1, len(freqs)-1])
            xmin = cr.start_hz
            ymin = min(fft_mag[begin_idx:end_idx])
            width = cr.end_hz - cr.start_hz
            height = max(fft_mag[begin_idx:end_idx]) - min(fft_mag[begin_idx:end_idx])

            rect = patches.Rectangle(
                (xmin, ymin),      # canto inferior esquerdo
                width,           # largura
                height,           # altura
                linewidth=5,
                edgecolor='orange',
                facecolor='none'
            )
            axs[i%5, i//5].add_patch(rect)
            axs[i%5, i//5].plot(freqs[begin_idx:end_idx], fft_mag[begin_idx:end_idx], 'r')
        axs[i%5, i//5].set_title(file_name[:5]+"..."+file_name[-9:] + f"| total carpet width = {carpet_detector.total_carpet_width:.2f}" )
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    data_folder = "part_1/data"
    plot_carpets(data_folder)
