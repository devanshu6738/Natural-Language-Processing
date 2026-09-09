# Natural Language Processing

A collection of Natural Language Processing (NLP) projects and experiments. This repository currently contains an **Emotion Detection Model** that classifies short pieces of text into one of six emotions using classic NLP preprocessing and machine learning classifiers.

## 📁 Repository Structure

```
Natural-Language-Processing/
└── Emotion Detection Model in NLP/
    ├── Emotion.ipynb   # Main notebook: preprocessing, training, evaluation, inference
    ├── train.txt       # Training data (16,000 labeled sentences)
    ├── val.txt         # Validation data (2,000 labeled sentences)
    └── test.txt        # Test data (2,000 labeled sentences)
```

---

## 😃 Emotion Detection Model in NLP

A text classification model that predicts the emotion behind a sentence — trained on the [Emotion Dataset](https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp) style corpus of English Twitter-like messages.

### Emotions Detected

The model classifies text into one of six emotion classes:

| Emotion | Example |
|---|---|
| 😢 Sadness | "i can go from feeling so hopeless to so damned hopeful..." |
| 😠 Anger | "im grabbing a minute to post i feel greedy wrong" |
| ❤️ Love | "i am ever feeling nostalgic about the fireplace..." |
| 😲 Surprise | — |
| 😨 Fear | "i am scared of what will happen next" |
| 😄 Joy | "i just achieved my goal and i'm so excited!" |

### Dataset

- **Format:** Semicolon-separated text files (`text;emotion`)
- **Train:** 16,000 samples
- **Validation:** 2,000 samples
- **Test:** 2,000 samples

### Pipeline

The notebook (`Emotion.ipynb`) walks through a complete NLP pipeline:

1. **Data Loading** — reads `train.txt` into a Pandas DataFrame and label-encodes the six emotion categories.
2. **Text Cleaning**
   - Lowercasing all text
   - Removing punctuation
   - Removing digits
   - Removing non-ASCII characters/emojis
3. **Stopword Removal** — using NLTK's English stopword list.
4. **Feature Extraction** — text is vectorized using:
   - `CountVectorizer` (Bag of Words)
   - `TfidfVectorizer` (TF-IDF)
5. **Model Training** — two classifiers are trained and compared on TF-IDF features:
   - Multinomial Naive Bayes
   - Logistic Regression
6. **Evaluation** — accuracy is measured on the held-out test split.
7. **Inference** — a `Predict_Emotion(text)` helper function returns the predicted emotion for any input sentence.

### Results

| Model | Test Accuracy |
|---|---|
| Multinomial Naive Bayes | ~66.1% |
| Logistic Regression | ~86.3% |

Logistic Regression on TF-IDF features clearly outperforms Naive Bayes on this dataset.

### Example Predictions

```python
Predict_Emotion("I just achieved my goal and I'm so excited!")
# → 'joy'

Predict_Emotion("I am going to the market.")
# → 'joy'

Predict_Emotion("Why does this always happen to me?")
# → 'sadness'

Predict_Emotion("I am scared of what will happen next.")
# → 'fear'
```

### Tech Stack

- **Language:** Python
- **Data handling:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **NLP:** NLTK (stopwords, tokenization)
- **ML:** scikit-learn (`CountVectorizer`, `TfidfVectorizer`, `MultinomialNB`, `LogisticRegression`, `train_test_split`, `accuracy_score`)

### How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/devanshu6738/Natural-Language-Processing.git
   cd "Natural-Language-Processing/Emotion Detection Model in NLP"
   ```
2. Install the dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn nltk scikit-learn
   ```
3. Launch Jupyter and open the notebook:
   ```bash
   jupyter notebook Emotion.ipynb
   ```
4. Run all cells in order. The notebook will download the required NLTK resources (`punkt`, `stopwords`) automatically.

### Possible Improvements

- Balance/inspect class distribution across the six emotions to check for class imbalance.
- Try additional models (SVM, Random Forest, or a fine-tuned transformer like BERT/DistilBERT).
- Use `val.txt` for proper hyperparameter tuning instead of only train/test splitting.
- Add lemmatization/stemming to the text-cleaning pipeline.
- Fix the digit/emoji-removal functions, which currently only inspect the first character of each string due to an early `return` inside the loop.
- Persist the trained model and vectorizer (e.g., with `joblib`) for reuse without retraining.

---

## 🚀 Future Additions

This repository is intended to grow with more NLP projects over time (e.g., sentiment analysis, named entity recognition, text summarization, chatbots).

## 📄 License

No license specified yet — consider adding one (e.g., MIT) if you plan to share or accept contributions.

## 🙋 Author

**Devanshu** — [@devanshu6738](https://github.com/devanshu6738)
