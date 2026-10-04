import re
import nltk
from datasets import load_dataset

nltk.download('punkt')
nltk.download('punkt_tab')

def load_raw_data():
    """Load TamilMixSentiment dataset from Hugging Face."""
    dataset = load_dataset("community-datasets/tamilmixsentiment")
    return dataset

def clean_text(text):
    """Basic cleaning for Tanglish social media comments."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # remove URLs
    text = re.sub(r"@\w+", "", text)                     # remove @mentions
    text = re.sub(r"[^a-zA-Z0-9\u0B80-\u0BFF\s]", " ", text)  # keep letters, numbers, Tamil script
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)            # "soooo" -> "soo"
    text = re.sub(r"\s+", " ", text).strip()              # collapse whitespace
    return text

def preprocess_dataset(dataset):
    """Apply cleaning to all splits."""
    def clean_batch(example):
        example["text"] = clean_text(example["text"])
        return example

    return dataset.map(clean_batch)

if __name__ == "__main__":
    ds = load_raw_data()
    print("Before cleaning:", ds["train"][0]["text"])

    ds_clean = preprocess_dataset(ds)
    print("After cleaning:", ds_clean["train"][0]["text"])
    ds_clean.save_to_disk("data/processed/tamilmix_clean")