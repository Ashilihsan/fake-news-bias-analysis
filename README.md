# Misinformation and Fake News Detection with Bias Analysis

This project aims to detect fake news and misinformation using state-of-the-art Natural Language Processing (NLP) techniques, specifically the **RoBERTa** model. A key focus of this repository is analyzing and mitigating **bias** across different news domains and categories (e.g., politics, business, entertainment).

## Model Architecture
This project utilizes **RoBERTa (Robustly Optimized BERT Pretraining Approach)**, specifically the `roberta-base` variant. RoBERTa is a state-of-the-art transformer-based model developed by Meta AI that improves upon the original BERT architecture by:
- Training on much larger datasets.
- Using dynamic masking instead of static masking.
- Removing the Next Sentence Prediction (NSP) objective.
- Training with larger batch sizes and for longer periods.

In this repository, the model is fine-tuned for binary classification (Fake vs. Real) using the `RobertaForSequenceClassification` implementation from the Hugging Face Transformers library.

## Project Overview
Fake news detection systems often exhibit biases depending on the training data. This project implements:
- A modular pipeline for loading multiple fake news datasets (ISOT, LIAR, Kaggle).
- Training and fine-tuning of a RoBERTa model.
- Evaluation of overall performance metrics (Accuracy, F1-score, Precision, Recall).
- **Bias Analysis**: Measuring False Positive Rates (FPR) and False Negative Rates (FNR) across different news categories to identify systemic biases.

## Directory Structure
- `data/`: Placeholder for datasets (see `data/README.md` for download instructions).
- `src/`: Modular Python scripts for data loading, model training, and metrics calculation.
- `saved_models/`: Directory where fine-tuned models are stored.
- `Fake_News_Bias_Analysis.ipynb`: Comprehensive Jupyter notebook demonstrating the full workflow.
- `requirements.txt`: Python dependencies.

## Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/fake-news-bias-analysis.git
   cd fake-news-bias-analysis
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Datasets
Please refer to [data/README.md](data/README.md) for details on how to acquire and structure the datasets. The project supports:
- **ISOT Fake News Dataset**
- **LIAR Dataset**
- **Kaggle Fake News Dataset**

## Usage
You can run the full analysis using the provided Jupyter notebook:
```bash
jupyter notebook Fake_News_Bias_Analysis.ipynb
```

The modular scripts in `src/` can also be used independently for custom training or evaluation pipelines.

## Bias Mitigation
The project includes a `calculate_class_weights` utility to handle imbalanced datasets, which can often be a source of bias in classification tasks.

## License
[MIT License](LICENSE)
