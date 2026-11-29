<!-- Excerpt copied verbatim from the open-access (CC BY 4.0) ScienceDirect HTML page https://www.sciencedirect.com/science/article/pii/S2772375524003514, fetched 2026-11-28; the PDF download was blocked. Only Highlights, Abstract and Sections 2.1-2.3 are copied here. -->

# Deep learning driven methodology for the prediction of mushroom moisture content using a novel LED-based portable hyperspectral imaging system

Kai Yang, Ming Zhao, Dimitrios Argyropoulos. Smart Agricultural Technology 10 (2025) 100747. doi 10.1016/j.atech.2024.100747

## Highlights

1D-CNN model based on the LED-HSI data achieved R p ² of 0.972, RMSEP of 4.70 % and RPD p of 6.29.

## Abstract

This study proposes a deep-learning driven methodology for the analysis of mushroom moisture content (MC) datasets acquired using a novel portable hyperspectral imaging (HSI) system. One-dimensional convolutional neural network (1D-CNN) was developed and validated to process the raw HSI data of white button mushrooms (Agaricus bisporus) for MC prediction. For comparison purposes, state-of-the-art machine learning algorithms, i.e., support vector machine regression (SVMR) and partial least squares regression (PLSR) were also investigated for the model development based on five spectra pre-processed methods using two different lighting systems i.e., enhanced light-emitting diode (LED) and tungsten halogen (TH). Overall, the predictive models based on the HSI data acquired using the LED lights (R p ² of 0.977, RMSEP of 4.27 %, and RPD p of 6.89) exhibited better performances on the prediction of mushroom MC than those models developed using the TH-HSI data (R p ² of 0.868, RMSEP of 10.69 %, and RPD p of 2.75). Specifically, the 1D-CNN model based on the raw LED-HSI data (R p ² of 0.972, RMSEP of 4.70 % and RPD p of 6.29) and the SVMR model based on multiplicative scatter correction (MSC) pretreated LED-HSI data (R p ² of 0.977, RMSEP of 4.27 %, and RPD p of 6.89) achieved exceptional predictive accuracy for mushroom MC. This finding highlights the effectiveness of the 1D-CNN model in the analysis of HSI data, which performed similarly to the SVMR model without requiring complex data preprocessing steps. In addition, the feasibility of employing a novel LED illumination system in conjunction with a portable HSI camera for the precise MC monitoring of button mushrooms was demonstrated in the present work.

## 2.1. Sample preparation

Fresh mushrooms (Agaricus bisporus) were purchased from a local mushroom farm in Dublin, Ireland. A total of 250 mushrooms which were free from mechanical damage and defects and with a cap diameter of 5 ± 0.5 cm, were selected for this study. Prior to the experiment, the stalks of the selected mushrooms were removed. Then, these mushrooms were properly labeled and stored in a refrigerator at 4 °C with a relative humidity (RH) of 80 %. For the experiment, to simulate the real storage environment, all the labeled mushrooms were placed on a shelf in the laboratory for 11 days at a temperature of 22 ± 2.2 °C and RH of 65 ± 11.2 % with all the mushroom caps facing upwards. About 50 samples were collected on selected days: on day 1, 3, 5, 7, and 11 of the experiment for both HSI imaging data acquisition and subsequent MC determination.

## 2.2. Hyperspectral imaging set-up and experiments (excerpt)

Hyperspectral images of collected mushroom samples (n = 250) were acquired using a portable HSI camera (Specim IQ, Specim Ltd., Oulu, Finland) combined with tungsten-halogen (TH) lamps and enhanced LED (Effilux, Les Ulis, France) lighting system, respectively. The camera covers the visible and near infrared (VNIR) wavelength range of 400–1000 nm with an increment of 3 nm and a spatial resolution of 512 × 512 pixels.

While for the image acquisition using TH lamps, TH lamps (245 W) were positioned at 50 cm with an angle of 45° towards the sample, and the objective lens of the camera was also placed 35 cm above the sample vertically.

Thus, two separate datasets were obtained using TH and LED lighting systems, respectively, and each dataset included the HSI images of the mushrooms (n = 250).

## 2.3. Moisture content measurements

The mass of mushroom samples was measured using a laboratory analytical balance after hyperspectral image acquisition and the mass of each mushroom sample was recorded as initial mass of the mushroom sample (M i ). An oven-dried method was used to evaluate the moisture content (MC) of each mushroom sample. Mushroom samples were dried at 103 ± 2 °C for 24 h until a constant mass (dry mass weight) was obtained.

## 2.4. (excerpt)

After background removal, random data splitting aimed to divide the datasets into calibration and validation datasets. Each mushroom was marked with a unique identification number to guarantee that the same sample is measured using both the LED and TH lighting sources.
