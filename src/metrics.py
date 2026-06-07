from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd
import numpy as np

def compute_overall_metrics(y_true, y_pred):
    """
    Computes overall Accuracy, Precision, Recall, and F1-score.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def compute_bias_metrics(df_eval, category_col='category'):
    """
    Analyzes bias across different categories in df_eval.
    df_eval must contain: ['y_true', 'y_pred', category_col]
    """
    results = []
    
    categories = df_eval[category_col].unique()
    
    for cat in categories:
        df_cat = df_eval[df_eval[category_col] == cat]
        
        if len(df_cat) == 0:
            continue
            
        y_true_cat = df_cat['y_true']
        y_pred_cat = df_cat['y_pred']
        
        acc = accuracy_score(y_true_cat, y_pred_cat)
        
        try:
            tn, fp, fn, tp = confusion_matrix(y_true_cat, y_pred_cat, labels=[0, 1]).ravel()
            
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
            fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        except ValueError:
            # Handles edge case where only one class is present
            fpr, fnr = np.nan, np.nan
        
        results.append({
            'category': cat,
            'count': len(df_cat),
            'accuracy': acc,
            'false_positive_rate': fpr,
            'false_negative_rate': fnr
        })
        
    return pd.DataFrame(results)

def calculate_class_weights(y_train):
    """
    Calculates class weights to handle imbalanced datasets natively.
    Returns: torch.Tensor
    """
    import torch
    class_counts = np.bincount(y_train)
    total_samples = len(y_train)
    
    # Inverse of class frequency
    weights = total_samples / (len(class_counts) * class_counts)
    return torch.tensor(weights, dtype=torch.float)
