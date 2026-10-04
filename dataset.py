from transformers import AutoTokenizer

MODEL_NAME = "xlm-roberta-base"  # or "bert-base-multilingual-cased" for mBERT

def get_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_dataset(dataset, tokenizer, max_length=128):
    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )
    return dataset.map(tokenize_batch, batched=True)