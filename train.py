import mlflow
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from data_prep import load_raw_data, preprocess_dataset
from dataset import get_tokenizer, tokenize_dataset
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

MODEL_NAME = "xlm-roberta-base"
NUM_LABELS = 3  # Positive, Negative, Mixed_feelings only
KEEP_LABELS = ["Positive", "Negative", "Mixed_feelings"]

def filter_relevant_labels(dataset):
    """Keep only Positive, Negative, Mixed_feelings — drop unknown_state and not-Tamil."""
    label_names = dataset["train"].features["label"].names
    keep_ids = [label_names.index(l) for l in KEEP_LABELS]

    def filter_fn(example):
        return example["label"] in keep_ids

    filtered = dataset.filter(filter_fn)

    label_map = {old: new for new, old in enumerate(keep_ids)}
    filtered = filtered.map(lambda x: {"label": label_map[x["label"]]})

    return filtered

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }

class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

def main():
    mlflow.set_experiment("tanglish-sentiment")

    ds = load_raw_data()
    ds = preprocess_dataset(ds)
    ds = filter_relevant_labels(ds)  # NEW: 3 labels only

    tokenizer = get_tokenizer()
    ds_tok = tokenize_dataset(ds, tokenizer)

    # NEW: compute class weights to handle remaining imbalance
    train_labels = ds_tok["train"]["label"]
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_labels),
        y=train_labels,
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float)
    print("Class weights:", class_weights)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    )

    args = TrainingArguments(
        output_dir="models/checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        report_to=[],
    )

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=ds_tok["train"],
        eval_dataset=ds_tok["validation"],
        compute_metrics=compute_metrics,
        class_weights=class_weights,
    )

    with mlflow.start_run():
        mlflow.log_params({
            "model": MODEL_NAME,
            "epochs": args.num_train_epochs,
            "batch_size": args.per_device_train_batch_size,
            "lr": args.learning_rate,
            "num_labels": NUM_LABELS,
        })

        trainer.train()
        eval_results = trainer.evaluate()
        mlflow.log_metrics(eval_results)

        trainer.save_model("models/checkpoints/best_model")
        tokenizer.save_pretrained("models/checkpoints/best_model")  # NEW: saves tokenizer too
        mlflow.log_artifacts("models/checkpoints/best_model", artifact_path="model")

    print("Training complete. Results:", eval_results)

if __name__ == "__main__":
    main()