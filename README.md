# FiveAgents

![FiveAgents Final Report Cover](docs/laporan-akhir/public/cover.png)

## Overview

A from-scratch machine learning classification project built in Python for predicting accommodation booking cancellations. Five algorithm families are implemented from scratch and benchmarked against scikit-learn estimators using stratified validation (seed 42) and Macro F1 as the primary metric. This repository contains the dataset, exploratory data analysis, main and per-model notebooks, modular experiment implementations, unit tests, generated artifacts, and the final report.

## Features

- From-scratch implementations of five classification families benchmarked against scikit-learn:
  - **K-Nearest Neighbors (KNN)**
  - **Decision Tree Learning (DTL)** with ID3, C4.5, and CART
  - **Logistic Regression**
  - **Support Vector Machine (SVM)**
  - **Naive Bayes** and **K-Dependence Bayesian Classifier (KDBC)**
- End-to-end main notebook covering EDA, preprocessing, baseline training, evaluation, error analysis, and submission generation.
- Dedicated per-model experiment notebooks and a reusable pipeline template.
- Stratified validation split (seed 42) with Macro F1, confusion matrices, and per-class precision, recall, and F1 analysis.
- Unit tests for baseline behavior, final pipelines, and cost-sensitive configuration selection.
- Saved outputs including `output/submission.csv`, DTL tree visualizations, Bayesian Network graphs, and the final report PDF.

## Project Structure

```text
data/                   Competition dataset (train.csv, test.csv) and dataset notes
notebooks/              Main notebook, per-model experiment notebooks, and pipeline template
src/
  eda/                  Exploratory data analysis code
  experiments/          From-scratch models, preprocessing, experiment runners, and model tests
tests/                  Unit tests for baselines, final pipelines, and cost-sensitive selection
output/
  eda/                  EDA visualizations
  experiments/          Experiment evaluation outputs
  knn/                  KNN experiment outputs
  final/model/          Final model artifacts
docs/
  laporan-akhir/        Final report PDF, LaTeX source, and cover image
requirements.txt        Python dependencies
README.md               Repository summary
```

## Dependencies & Prerequisites

- **Python 3** with `pip`
- **Jupyter Notebook** or Jupyter-compatible IDE (for running `.ipynb` files)
- Python packages pinned in `requirements.txt`:
  - `numpy==2.5.4`
  - `pandas==3.1.1`
  - `matplotlib==3.11.2`
  - `scikit-learn==1.9.1`
  - `ipykernel==7.4.0`
  - `threadpoolctl==3.8.0`

## How to Run

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Run the main notebook

From the repository root, open and run all cells sequentially:

```bash
jupyter notebook notebooks/Notebook_FiveAgents_Tugas_Besar_2_IF3170_Inteligensi_Artifisial_2026_2027.ipynb
```

The notebook reads data from `data/` and writes predictions and artifacts to `output/` (including `output/submission.csv`).

### 3. Per-model experiment notebooks

- [K-Nearest Neighbors](notebooks/KNN_Final-Pipeline.ipynb)
- [Decision Tree Learning](notebooks/DTL_Final-Pipeline.ipynb)
- [Logistic Regression](notebooks/Logistic_Regression_Final-Pipeline.ipynb)
- [Support Vector Machine](notebooks/SVM_Final-Pipeline.ipynb)
- [Naive Bayes](notebooks/Naive_Bayes_Final-Pipeline.ipynb)
- [Model Pipeline Template](notebooks/Model_Pipeline_Template.ipynb)

### 4. Run tests

```bash
python -m unittest discover -s tests -v
```

### 5. Final report

The final report PDF is available at [IF3170_G11_ThreeAgents.pdf](docs/laporan-akhir/IF3170_G11_ThreeAgents.pdf), with its LaTeX source and references in the same folder.

## Contributor

**Group G03 - FiveAgents**

| Name | Student ID |
| --- | ---: |
| Kevin Wirya Valerian | 13524019 |
| Vincent Rionarlie | 13524031 |
| Emilio Justin | 13524043 |
| Arina Azka | 13524049 |
| Muhammad Aufar Rizqi Kusuma | 13524061 |