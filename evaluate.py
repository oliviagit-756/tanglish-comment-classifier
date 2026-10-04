from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from data_prep import load_raw_data, preprocess_dataset
from dataset import tokenize_dataset
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

MODEL_PATH = "models/checkpoints/best_model"

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {}  # detailed report printed separately below

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

    ds = load_raw_data()
    ds = preprocess_dataset(ds)
    ds_tok = tokenize_dataset(ds, tokenizer)

    args = TrainingArguments(output_dir="tmp_eval", per_device_eval_batch_size=32, report_to=[])
    trainer = Trainer(model=model, args=args, compute_metrics=compute_metrics)

    predictions = trainer.predict(ds_tok["test"])
    preds = np.argmax(predictions.predictions, axis=1)
    labels = predictions.label_ids

    label_names = ds["train"].features["label"].names

    print(classification_report(labels, preds, target_names=label_names))
    print("Confusion Matrix:")
    print(confusion_matrix(labels, preds))

if __name__ == "__main__":
    main()