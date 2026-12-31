# 💬 Tanglish Comment Classifier

An AI-powered sentiment classification system designed to understand and classify **Tanglish (Tamil + English)** social media comments using multilingual transformer models.

##  Project Overview

Tanglish is a widely used form of communication on social media, where Tamil and English are mixed within a single sentence. Traditional sentiment analysis models often struggle to understand such code-mixed languages.

This project addresses that challenge by fine-tuning **XLM-RoBERTa**, a pretrained multilingual transformer model, to accurately identify sentiments in Tanglish comments.

##  Key Features

- Tamil-English code-mixed language processing.
- Multiclass sentiment classification.
- Fine-tuned XLM-RoBERTa transformer model.
- Context-aware sentiment understanding.
- Performance optimization through hyperparameter tuning.
- Achieved **86% classification accuracy**.

##  Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Transformer model integration |
| XLM-RoBERTa | Multilingual language model |
| NLP | Text processing and sentiment analysis |

##  Model Architecture

The project utilizes XLM-RoBERTa, a multilingual transformer model pretrained on text from 100 languages, making it suitable for multilingual and code-mixed text classification.

### Project Workflow

```text
Tanglish Comment
       ↓
Text Preprocessing
       ↓
Tokenization
       ↓
Fine-tuned XLM-RoBERTa
       ↓
Sentiment Classification
       ↓
Positive / Negative / Mixed
```

##  Example Predictions

Illustrative examples of the expected classification:

| Input Comment | Expected Sentiment |
|---|---|
| Semma video, super ah iruku! | Positive |
| Romba mokka, waste of time | Negative |
| Content nalla iruku but editing improve pannalam | Mixed |
| Vera level performance bro! | Positive |
| Enaku suthama pudikala | Negative |

##  Model Performance

| Metric | Result |
|---|---|
| Classification Accuracy | 86% |
| Model | XLM-RoBERTa |
| Learning Approach | Transfer Learning & Fine-tuning |
| Classification Type | Multiclass |
| Language | Tamil-English (Tanglish) |

##  Challenges and Solutions

During the initial training phase, the model frequently misclassified negative comments as positive.
To address this issue, hyperparameter tuning was performed to improve the model's classification performance and sentiment understanding.

## Key Learnings

- Natural Language Processing for code-mixed languages.
- Multilingual transformer architectures.
- Transfer learning and model fine-tuning.
- Hyperparameter optimization.
- Sentiment classification and model evaluation.

##  Author

**Olivia Mercy Francina J**

AI & Data Science | Machine Learning | Natural Language Processing | Generative AI

---

⭐ If you find this project interesting, consider giving this repository a star!
