import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import time
import copy
def train_roberta(model, train_dataset, val_dataset, device, epochs=2, batch_size=16, class_weights=None):
    """
    Trains the RoBERTa model with an optional class weight vector for bias mitigation.
    """
    model.to(device)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Added weight_decay=0.01 (L2 Regularization) to penalize the model for relying too heavily on specific neurons
    optimizer = AdamW(model.parameters(), lr=2e-5, eps=1e-8, weight_decay=0.01)
    
    total_steps = len(train_loader) * epochs
    
    # Warmup steps (10% of total steps) prevents aggressive updates early on that can lead to rapid overfitting
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    
    if class_weights is not None:
        class_weights = class_weights.to(device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    else:
        loss_fn = torch.nn.CrossEntropyLoss()

    best_val_loss = float('inf')
    
    for epoch_i in range(epochs):
        print(f'======== Epoch {epoch_i + 1} / {epochs} ========')
        t0 = time.time()
        
        total_train_loss = 0
        model.train()
        
        for step, batch in enumerate(tqdm(train_loader, desc="Training")):
            b_input_ids = batch['input_ids'].to(device)
            b_input_mask = batch['attention_mask'].to(device)
            b_labels = batch['labels'].to(device)
            
            optimizer.zero_grad()        
            
            outputs = model(b_input_ids, token_type_ids=None, attention_mask=b_input_mask)
            logits = outputs.logits
            
            loss = loss_fn(logits, b_labels)
            total_train_loss += loss.item()
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            scheduler.step()
            
        avg_train_loss = total_train_loss / len(train_loader)
        print(f"  Average training loss: {avg_train_loss:.2f}")
        
        # Validation
        model.eval()
        total_val_loss = 0
        val_accuracy = 0
        
        for batch in tqdm(val_loader, desc="Validation"):
            b_input_ids = batch['input_ids'].to(device)
            b_input_mask = batch['attention_mask'].to(device)
            b_labels = batch['labels'].to(device)
            
            with torch.no_grad():
                outputs = model(b_input_ids, token_type_ids=None, attention_mask=b_input_mask)
                logits = outputs.logits
                loss = loss_fn(logits, b_labels)
                
            total_val_loss += loss.item()
            
            preds = torch.argmax(logits, dim=1).flatten()
            val_accuracy += (preds == b_labels).cpu().numpy().mean()
            
        avg_val_loss = total_val_loss / len(val_loader)
        avg_val_accuracy = val_accuracy / len(val_loader)
        
        print(f"  Validation Loss: {avg_val_loss:.2f}")
        print(f"  Validation Accuracy: {avg_val_accuracy:.2f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            print("  >> Saved new best model weights!")
            
    if 'best_model_state' in locals() and best_model_state is not None:
        model.load_state_dict(best_model_state)
        print("\nTraining complete. Loaded best model weights (lowest val loss).")
        
    return model

def evaluate_model(model, test_dataset, device, batch_size=16):
    """
    Evaluates model and returns true labels and predictions.
    """
    model.eval()
    model.to(device)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    all_preds = []
    all_labels = []
    
    for batch in tqdm(test_loader, desc="Testing"):
        b_input_ids = batch['input_ids'].to(device)
        b_input_mask = batch['attention_mask'].to(device)
        b_labels = batch['labels'].to(device)
        
        with torch.no_grad():
            outputs = model(b_input_ids, token_type_ids=None, attention_mask=b_input_mask)
            logits = outputs.logits
            
        preds = torch.argmax(logits, dim=1).flatten().cpu().numpy()
        labels = b_labels.cpu().numpy()
        
        all_preds.extend(preds)
        all_labels.extend(labels)
        
    return all_labels, all_preds
