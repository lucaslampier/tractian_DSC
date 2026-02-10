# Data Scientist Challenge
How to run the codes:

### Clone the repository
```bash
git clone https://github.com/lucaslampier/tractian_DSC.git
cd tractian_DSC
```
### Install the dependencies
```bash
pip install -r requirements.txt
```

## Part 1 - Carpet detector 
The main code for the part 1 of the challenge is located in
`part_1/final_model/carpet_detector.py`.

To run it, execute the script from the repository root folder:

```bash 
python part_1/final_model/carpet_detector.py
```
The output is the image below, which contains the results for all provided test samples.
In the title of each sample, the value of the newly created indicator is shown. This indicator corresponds to the **sum of the detected carpet widths**.

The carpet widths were selected to characterize severity, since the number of randomly generated peaks appears to represent the carpet region better than peak intensity alone. From the image, the sample with the most severe carpet symptom corresponds to the signal in the file
`555cbc73-5a58-53a2-b432-c415f46e8c7c.csv` with a total bandwidth of 2213.13 Hz.

![carped detector output](part_1/carpet_regions.png)

The main idea of the algorithm is to detect all peaks in the spectrum and retain only those frequency bands where the **peak density** (number of peaks per frequency band) exceeds a predefined threshold. Additionally, a carpet region must have a **minimum width of 70 Hz**, and frequency blocks starting below **1000 Hz are eliminated**. The Fast Fourier transform is used to get the spectra, the zero padding interpolation is applyed to improve the peak definition and the hanning window if used to avoid spectral leakage.

The development and testing of the methodology can be folloewed in the jupyter notebook: `part_1/Exploratory_analysis.ipynb`

The carpet regions for each file are:

``` bash
___________________

File: f26b0d46-fb3e-5a2f-9121-73653390cb09.csv
Carpet regions:
         - begin (Hz): 3064.63, end (Hz): 4074.85
         - begin (Hz): 4172.32, end (Hz): 4468.69

___________________

File: b4cbcfe4-09db-5bd3-ae42-c6bf0ab67b91.csv
Carpet regions:
         - begin (Hz): 3164.17, end (Hz): 4199.51

___________________

File: ce31ebce-aa58-5112-9643-89c4559dd5ae.csv
Carpet regions:
         - begin (Hz): 1907.25, end (Hz): 2487.94
         - begin (Hz): 3038.79, end (Hz): 3450.96

___________________

File: 75a0970d-7c9a-5fd4-9a83-80cddf68ce6c.csv
Carpet regions:
         - begin (Hz): 3477.96, end (Hz): 4711.26

___________________

File: 11d8b435-ba4a-564f-b0e8-d5cbed8adbb2.csv
Carpet regions:
         - begin (Hz): 2878.82, end (Hz): 3920.61

___________________

File: 6dbf3276-3d5a-5c9f-930e-09da6ec60243.csv
Carpet regions:
         - begin (Hz): 2948.80, end (Hz): 4505.45

___________________

File: ccd17931-56bc-5470-8a47-89356b267edd.csv
Carpet regions:
         - begin (Hz): 2346.71, end (Hz): 2784.24
         - begin (Hz): 3361.98, end (Hz): 4186.28

___________________

File: e45bb50b-c9e8-560b-bb90-1946e68be430.csv
Carpet regions:

___________________

File: b3f7bc7a-5414-5112-9028-49f4fd4a9072.csv
Carpet regions:
         - begin (Hz): 2544.12, end (Hz): 3527.77

___________________

File: 771e32b1-39b4-5a58-bb2b-c618ce2701d8.csv
Carpet regions:
         - begin (Hz): 1960.99, end (Hz): 2579.24
         - begin (Hz): 3122.37, end (Hz): 3987.71

___________________

File: 555cbc73-5a58-53a2-b432-c415f46e8c7c.csv
Carpet regions:
         - begin (Hz): 2587.62, end (Hz): 2735.00
         - begin (Hz): 2756.74, end (Hz): 3435.66
         - begin (Hz): 4399.68, end (Hz): 4909.47
         - begin (Hz): 5027.86, end (Hz): 5392.68
         - begin (Hz): 5414.43, end (Hz): 5682.61
         - begin (Hz): 6791.59, end (Hz): 7035.62

___________________

File: ad57d6b2-f816-5bb2-b4e8-191404207168.csv
Carpet regions:
         - begin (Hz): 4684.24, end (Hz): 5531.53

___________________

File: 9da3a9bb-65e4-5899-9280-cdd730913e87.csv
Carpet regions:
         - begin (Hz): 2419.37, end (Hz): 2592.15
         - begin (Hz): 3204.73, end (Hz): 4334.65

___________________

File: 3186c48d-fc24-5300-910a-6d0bafdd87ea.csv
Carpet regions:
         - begin (Hz): 1614.95, end (Hz): 2356.47
         - begin (Hz): 3763.93, end (Hz): 3912.63
         - begin (Hz): 6061.11, end (Hz): 6308.62

___________________

File: 82e91f2f-4ed5-5591-9617-0ff6f3b0e0c1.csv
Carpet regions:
         - begin (Hz): 2354.78, end (Hz): 2799.48
         - begin (Hz): 2823.66, end (Hz): 2922.87
         - begin (Hz): 3292.54, end (Hz): 3613.85
         - begin (Hz): 3638.04, end (Hz): 4675.01
```

## Part 2 - Looseness predictor

The main code for the part 1 of the challenge is located in
`part_2/final_model/looseness_predictor.py`.

By looking at a sample of the spectrum from a healthy and a loose sample, it is possible to see that the loose files generate high peaks, especially at the beginning of the spectrum, and the healthy sample most of the time has a main peak with random peaks in its surroundings (not all, but a significant part of them).

![loose_vs_normal_fft](part_2/images/loose_vs_normal_fft.png)

So, as the peaks of healthy and failure samples spread differently over the spectrum, to detect the loose samples, the skewness of the spectrum and the standard deviation of the derivative of the spectrum of each axis were calculated as features. When the features are shown with t-SNE, the following feature space can be seen:

![tsne-features](part_2/images/tsne-features.png)

It is possible to see a good separation of the two classes, so a simple model, a random forest classifier, was trained. Also, a small grid search was used to find good hyperparameters for the model. The training data were split into training and test sets (stratified to keep the proportion of healthy and loose samples), and the classification report was satisfactory, with an F1 score over 0.9:

![train_test_result](part_2/images/train_test_result.png)

Before using the pipeline on the real test features, they have to be preprocessed, because they have double the sampling rate of the training samples and also have different lengths. To standardize them, they are first filtered with a Butterworth filter with a cutoff of approximately 3600 Hz to avoid aliasing, and then the frequency sampling is decimated to be similar to the training samples. Only then is the pipeline applied to infer the test features, and the result is presented below:

![classification_result](part_2/images/classification_result.png)

By performing a visual inspection of the spectra from all test samples (which can be seen at the end of the Jupyter notebook `part_2/Exploratory_analysis_looseness_predictor`.ipynb), the classification result is in line with the visual inspection of the test spectra.

The step-by-step method used to create the code can be seen in `part_2/Exploratory_analysis_looseness_predictor.ipynb`.