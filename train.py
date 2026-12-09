import json
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

LOCAL_MODEL_DIR = "./models/semantix_codet5"
BASE_MODEL_NAME = "Salesforce/codet5-base"
OUTPUT_DIR = "./models/semantix_codet5"
TRAIN_DATA_PATH = "dataset/train.json"
VAL_DATA_PATH = "dataset/validation.json"


class CodeT5JsonDataset(Dataset):
    """Lightweight PyTorch Dataset for CodeT5 seq2seq fine-tuning."""

    def __init__(self, records, tokenizer, max_source_len=256, max_target_len=32):
        self.samples = []
        for item in records:
            model_inputs = tokenizer(
                item["input"],
                max_length=max_source_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            labels = tokenizer(
                item["target"],
                max_length=max_target_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )["input_ids"].squeeze(0)

            labels[labels == tokenizer.pad_token_id] = -100

            self.samples.append({
                "input_ids": model_inputs["input_ids"].squeeze(0),
                "attention_mask": model_inputs["attention_mask"].squeeze(0),
                "labels": labels,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Initializing Pure PyTorch CodeT5 Fine-Tuning on {device}...")

    source_dir = LOCAL_MODEL_DIR if os.path.exists(LOCAL_MODEL_DIR) else BASE_MODEL_NAME
    tokenizer = AutoTokenizer.from_pretrained(source_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(source_dir)
    model.to(device)

    with open(TRAIN_DATA_PATH, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    with open(VAL_DATA_PATH, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    train_dataset = CodeT5JsonDataset(train_data, tokenizer)
    val_dataset = CodeT5JsonDataset(val_data, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    epochs = 15

    print(f"[INFO] Training on {len(train_dataset)} examples ({len(val_dataset)} validation) for {epochs} epochs...")

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / max(len(train_loader), 1)

        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
                total_val_loss += outputs.loss.item()

        avg_val_loss = total_val_loss / max(len(val_loader), 1)
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"[SUCCESS] Fine-tuned model saved to: {OUTPUT_DIR}")