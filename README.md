# Mouse Movement Tracking

A computer vision project exploring how animal movement can be tracked and analyzed using video recordings.

The project compares two image processing methods, grayscale thresholding and background subtraction, to estimate the position of a mouse throughout a video. These positions are then used to calculate movement distance, speed, and periods of low activity.

## Results

Both methods returned a position for all 2,330 video frames.

The grayscale method performed slightly better, with an average localization error of 5.03 pixels compared to 5.99 pixels for background subtraction. Accuracy was evaluated using 29 separately labeled images.

![Results](results/analysis.png)

## Technologies

Python - main programming language

OpenCV - image processing and tracking

NumPy and pandas - data analysis

Matplotlib - visualization

## Running the project

Install the required libraries and run the following commands:

```
pip install -r requirements.txt
python download_data.py
python track.py
python analyze.py
```

The processed video and analysis are generated in the results folder.

## Limitations

The tracking methods were tested in a controlled environment with a single mouse. Performance may differ with poor lighting, complex backgrounds, or multiple animals.

## Data

[DeepLabCut Mouse Dataset](https://deeplabcut.github.io/DeepLabCut/examples/COLAB/COLAB_DEMO_mouse_openfield.html) - Mathis et al. (2018).

