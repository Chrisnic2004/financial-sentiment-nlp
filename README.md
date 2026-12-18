# Does Financial Sentiment Transfer Between Tweets and News?

Final project for CSCI 49362 (Natural Language Processing), Hunter College, Fall 2026. Christian McDonald.

This project measures how much a financial sentiment classifier loses when it is trained on one kind of text (financial tweets or financial news sentences) and tested on the other. It compares a TF-IDF + logistic regression baseline with fine-tuned BERT, and tests whether training on both domains fixes the drop.

## Research questions

1. How much does macro F1 drop when a model trained on one domain is tested on the other?
2. Is fine-tuned BERT more robust to the shift than a TF-IDF baseline?
3. Does training on both domains recover in-domain performance on each test set?

## Data

Both datasets are downloaded automatically by the notebook.

| Domain | Source | Train / dev / test |
|---|---|---|
| Tweets | [zeroshot/twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (Bearish / Neutral / Bullish mapped to negative / neutral / positive) | 8,588 / 955 / 2,388 |
| News | [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank), 75% annotator agreement subset | 2,482 / 276 / 690 |

Extra training sets: a size-matched tweet subset (2,482 tweets) and both domains combined (11,070).

## Models

- Majority class (always neutral)
- TF-IDF (word 1-2 grams + character 2-5 grams) + logistic regression, balanced class weights, C chosen on dev
- `bert-base-uncased` fine-tuned for 3 epochs, learning rate 2e-5, batch size 32, max length 96, best epoch by dev macro F1

## Results (macro F1)

| Model | Trained on | Tweets test | News test |
|---|---|---|---|
| Majority | either | 0.264 | 0.255 |
| TF-IDF | Tweets | 0.769 | 0.619 |
| TF-IDF | Tweets (size-matched) | 0.694 | 0.565 |
| TF-IDF | News | 0.448 | 0.822 |
| TF-IDF | Both | 0.766 | 0.827 |
| BERT | Tweets | 0.840 | 0.807 |
| BERT | Tweets (size-matched) | 0.742 | 0.702 |
| BERT | News | 0.630 | 0.907 |
| BERT | Both | 0.835 | **0.939** |

Key findings: crossing domains costs 0.10 to 0.32 macro F1; BERT's transfer gap is smaller than TF-IDF's in every direction; training on both domains matches the tweet-only model on tweets and beats the news-only model on news.

## How to run

1. Open `financial-sentiment-domain-shift.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Runtime > Change runtime type > T4 GPU.
3. Runtime > Run all. The full run takes about 15 minutes.

To run locally instead: `pip install -r requirements.txt`, then run the notebook with a CUDA GPU (it also runs on CPU, but BERT training is much slower).

## Notebook sections

1. Data loading, label mapping, splits and vocabulary coverage
2. Evaluation setup
3. Baselines (majority class, TF-IDF + logistic regression)
4. Fine-tuned BERT
5. Results tables, transfer gaps, bar chart, confusion matrices
6. Error analysis (shift-caused errors)
7. Conclusions
