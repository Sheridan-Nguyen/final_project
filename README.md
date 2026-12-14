# ENG 417A: Final project
*Author: Sheridan Nguyen*
*Date: 12/13/2026*

## Introduction
This repository contains everything needed to run two kinds of image classification model, Vision Transformers (ViT) and Convolutional Neural Network (CNN), on a radical detection (RD) task, here generalized as multilabel image classification. This was used to conduct my study, as outlined in `latex/417a_fp.pdf`.

### Repository structure

`latex/`: Contains the paper as well as all the Latex-related files.

`output_models/`: Contains the `trainer_state.json` files outputted by my experiments.

`statistics/`: Data summaries in `raw/`, plots in `plots/`, and the R code I used to make these plots in `interpret.R`. The rest includes the R environment.

`BF_label.txt`: The radicals/labels.

`cnn.py` and `vit.py`: These files handle training and evaluation with CNNs and ViTs, respectively. However, they each only conduct one training and evaluation loop on a single dataset, using a single model. In order to replicate my experiments, you have to manually and sequentially fill in the desired models and datasets. They definitely could have been better parameterized, but I would rather not have to think about the already messy scope resolution (as they use CPU multiprocessors for their dataloaders).

`datasets.zip`: The compressed datasets.

`environment.yaml`: Contains required packages for both the above `.py` files.

`json_reader.py`: Reads model logs and write `.csv` summaries. As above, very poorly implemented.

`README.md`: That's this file!

## Installation

None needed! Just unzip `datasets.zip` and hope that the text within was encoded and will be decoded without issue.

## Running

1. Update (i) models; (ii) dataset directories; and (iii) output directories in `cnn.py` and `vit.py`. These are at lines (i) 135, 162; (ii) 130, 157; and (iii) 76, 102 in the respective files.
2. Run `cnn.py` and/or `vit.py` to get output weights.
4. Update `json_reader.py` to match the output nomenclature, wherever the last checkpoint is.
4. Run `json_reader.py` to get statistical summaries. 
5. Run `statistics/interpret.R` to get the plots.

## Citation

```
@misc{Nguyen26,
    title={Universal OCR for the Chinese family of scripts: Searching for an optimal radical detector},
    url={},
    journal={GitHub},
    year={2026},
    author={Nguyen, Sheridan}
}
```