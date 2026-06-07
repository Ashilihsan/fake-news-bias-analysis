import pandas as pd
import os

def load_isot_dataset(data_dir="data/ISOT"):
    """
    Loads ISOT dataset from the expected directory.
    Returns standard dataframe with columns: ['text', 'label', 'category', 'dataset']
    label: 1 = Fake, 0 = Real
    """
    fake_path = os.path.join(data_dir, "Fake.csv")
    true_path = os.path.join(data_dir, "True.csv")
    
    if not (os.path.exists(fake_path) and os.path.exists(true_path)):
        print(f"ISOT files not found in {data_dir}. Expected Fake.csv and True.csv")
        return None
        
    df_fake = pd.read_csv(fake_path)
    df_true = pd.read_csv(true_path)
    
    df_fake['label'] = 1
    df_true['label'] = 0
    
    df = pd.concat([df_fake, df_true], ignore_index=True)
    
    # Combine title and text for a richer text representation
    df['text'] = df['title'] + " " + df['text']
    df['category'] = df['subject']
    df['dataset'] = 'ISOT'
    
    return df[['text', 'label', 'category', 'dataset']].dropna().reset_index(drop=True)


def load_liar_dataset(data_dir="data/LIAR", split="all"):
    """
    Loads LIAR dataset.
    Maps labels to binary: 1 = Fake (pants-fire, false, barely-true)
                          0 = Real (half-true, mostly-true, true)
    Returns standard dataframe with columns: ['text', 'label', 'category', 'dataset']
    """
    splits = ["train", "valid", "test"] if split == "all" else [split]
    
    # LIAR TSV doesn't always have headers, standard column structure:
    cols = [
        "id", "label", "statement", "subject", "speaker", "job_title", 
        "state_info", "party_affiliation", "barely_true_counts", 
        "false_counts", "half_true_counts", "mostly_true_counts", 
        "pants_on_fire_counts", "context"
    ]
    
    dfs = []
    for s in splits:
        file_path = os.path.join(data_dir, f"{s}.tsv")
        if os.path.exists(file_path):
            curr_df = pd.read_csv(file_path, sep="\t", header=None, names=cols, quoting=3)
            dfs.append(curr_df)
            
    if not dfs:
        print(f"No LIAR files found in {data_dir}")
        return None
        
    df = pd.concat(dfs, ignore_index=True)
    
    original_labels = ['pants-fire', 'false', 'barely-true', 'half-true', 'mostly-true', 'true']
    fake_labels = ['pants-fire', 'false', 'barely-true']
    
    # Filter out anything unexpected
    df = df[df['label'].isin(original_labels)]
    
    df['binary_label'] = df['label'].apply(lambda x: 1 if x in fake_labels else 0)
    
    # Currently we only use 'statement' as text. 
    # For LIAR, WHO said it and WHERE they said it is extremely predictive.
    # We will prepend the speaker and context to the text string.
    speaker = df['speaker'].fillna("Unknown")
    context = df['context'].fillna("Unknown")
    
    df['text'] = "Speaker: " + speaker + " | Context: " + context + " | Statement: " + df['statement']
    
    df['category'] = df['subject'].astype(str) + " | " + df['party_affiliation'].astype(str)
    df['dataset'] = 'LIAR'
    
    df['label'] = df['binary_label']
    
    return df[['text', 'label', 'category', 'dataset']].dropna().reset_index(drop=True)


def load_kaggle_dataset(data_dir="data/Kaggle", split="train"):
    """
    Loads Kaggle Fake News dataset.
    Returns standard dataframe with columns: ['text', 'label', 'category', 'dataset']
    """
    file_path = os.path.join(data_dir, f"{split}.csv")
    
    if not os.path.exists(file_path):
        print(f"Kaggle file not found: {file_path}")
        return None
        
    df = pd.read_csv(file_path)
    
    if 'text' not in df.columns or 'label' not in df.columns:
        print("Required columns (text, label) not in Kaggle dataset.")
        return None
        
    df['text'] = df['title'].fillna("") + " " + df['text'].fillna("")
    df['category'] = df['author'].fillna("Unknown")
    df['dataset'] = 'Kaggle'
    
    return df[['text', 'label', 'category', 'dataset']].dropna().reset_index(drop=True)
