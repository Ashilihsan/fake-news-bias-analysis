import json

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Misinformation / Fake News Detection with Bias Analysis\n",
    "\n",
    "This notebook covers the complete pipeline for analyzing fake news using RoBERTa, including data loading, training, and evaluating bias across different topics/domains. It utilizes the modular logic defined in the `src/` directory."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "%pip install -r \"requirements.txt\"\\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import torch\n",
    "import pandas as pd\n",
    "from sklearn.model_selection import train_test_split\n",
    "\n",
    "import sys\n",
    "import os\n",
    "sys.path.append(os.path.abspath('src'))\n",
    "\n",
    "from data_loader import load_isot_dataset, load_liar_dataset, load_kaggle_dataset\n",
    "from model_utils import FakeNewsDataset, get_tokenizer_and_model\n",
    "from trainer import train_roberta, evaluate_model\n",
    "from metrics import compute_overall_metrics, compute_bias_metrics, calculate_class_weights\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "# Check for local GPU\n",
    "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n",
    "print(f\"Using device: {device}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Load Data\n",
    "Ensure you have downloaded the datasets manually and placed them in the `data/` directory based on the `data/README.md` instructions."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "DATASET_CHOICE = 'ISOT'  # OPTIONS: 'ISOT', 'LIAR', 'Kaggle'\n",
    "\n",
    "if DATASET_CHOICE == 'ISOT':\n",
    "    df = load_isot_dataset()\n",
    "elif DATASET_CHOICE == 'LIAR':\n",
    "    df = load_liar_dataset() # Loads train split by default\n",
    "elif DATASET_CHOICE == 'Kaggle':\n",
    "    df = load_kaggle_dataset()\n",
    "\n",
    "if df is not None:\n",
    "    print(f\"Loaded {len(df)} records from {DATASET_CHOICE}\")\n",
    "    display(df.head())\n",
    "else:\n",
    "    print(\"Dataset files not found. Please check data/ directory.\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Preprocess & Tokenize"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Sample the dataset for quicker testing. Remove this for full training.\n",
    "if df is not None:\n",
    "    df = df.sample(n=len(df), random_state=42) # Shuffle\n",
    "\n",
    "    train_df, test_val_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df['label'])\n",
    "    val_df, test_df = train_test_split(test_val_df, test_size=0.5, random_state=42, stratify=test_val_df['label'])\n",
    "\n",
    "    tokenizer, model = get_tokenizer_and_model('roberta-base', num_labels=2)\n",
    "\n",
    "    train_dataset = FakeNewsDataset(train_df['text'].tolist(), train_df['label'].tolist(), tokenizer, max_length=128)\n",
    "    val_dataset = FakeNewsDataset(val_df['text'].tolist(), val_df['label'].tolist(), tokenizer, max_length=128)\n",
    "    test_dataset = FakeNewsDataset(test_df['text'].tolist(), test_df['label'].tolist(), tokenizer, max_length=128)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Train Model with Bias Mitigation (Class Weights)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "if df is not None:\n",
    "    # Calculate class weights for simple bias mitigation against class imbalance\n",
    "    weights = calculate_class_weights(train_df['label'].tolist())\n",
    "    print(f\"Computed Class Weights: {weights}\")\n",
    "\n",
    "    # Train model. Adjust batch_size and epochs strictly according to your GPU memory.\n",
    "    model = train_roberta(model, train_dataset, val_dataset, device, epochs=2, batch_size=16, class_weights=weights)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Evaluation & Bias Analysis"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "if df is not None:\n",
    "    true_labels, predictions = evaluate_model(model, test_dataset, device)\n",
    "    \n",
    "    # Overall Metrics\n",
    "    overall_metrics = compute_overall_metrics(true_labels, predictions)\n",
    "    print(\"--- Overall Performance ---\")\n",
    "    for k, v in overall_metrics.items():\n",
    "        print(f\"{k.capitalize()}: {v:.4f}\")\n",
    "\n",
    "    # Construct df for bias analysis\n",
    "    eval_df = pd.DataFrame({\n",
    "        'y_true': true_labels,\n",
    "        'y_pred': predictions,\n",
    "        'category': test_df['category'].tolist()\n",
    "    })\n",
    "\n",
    "    # Bias Analysis by Category/Topic/Domain\n",
    "    bias_report = compute_bias_metrics(eval_df)\n",
    "    print(\"\\n--- Bias Analysis by Category ---\")\n",
    "    display(bias_report.sort_values(by='count', ascending=False).head(10))\n",
    "    \n",
    "    # Plotting\n",
    "    plt.figure(figsize=(10,6))\n",
    "    sns.barplot(data=bias_report.sort_values(by='count', ascending=False).head(10), \n",
    "                x='false_positive_rate', y='category', orient='h')\n",
    "    plt.title('False Positive Rate (Bias) across Top Categories')\n",
    "    plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.0"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open("Fake_News_Bias_Analysis.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)
print("Notebook generated.")
