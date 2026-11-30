# Lab 01 - Sentiment Analysis Using Traditional Machine Learning

## Objective
To practise basic NLP tasks: text preprocessing, Bag-of-Words representation, training a classical ML model and evaluating it on the UCI Sentiment Labelled Sentences dataset.

## Tasks and Implementation
Notebook: [Lab01_Sentiment.ipynb](notebook/Lab01_Sentiment.ipynb)

1. Loaded the IMDB subset of the dataset (748 sentences)
2. Preprocessed text (lowercase, removed punctuation and extra spaces, created clean_text column)
3. Explored positive and negative examples and frequent words
4. Split data into train and test sets (80/20)
5. Created Bag-of-Words features with CountVectorizer
6. Trained Logistic Regression (and LinearSVC)
7. Evaluated using accuracy, precision, recall and F1
8. Tested the model on new sentences

## Results and Evidence

### Data loading
![Load data](screenshot/Lab01_screenshots/lab01_load_data.png)

### Preprocessing
![Preprocessing](screenshot/Lab01_screenshots/lab01_preprocessing.png)

### Data exploration
![Examples](screenshot/Lab01_screenshots/lab01_explore_examples.png)
![Positive and negative words](screenshot/Lab01_screenshots/lab01_explore_words_pos%20and%20neg.png)
![Positive chart](screenshot/Lab01_screenshots/lab01_explore_words_pos%20chart.png)
![Negative chart](screenshot/Lab01_screenshots/lab01_explore_words_neg%20chart.png)

### Model training
![BOW and model](screenshot/Lab01_screenshots/lab01_bow_model.png)

### Evaluation
![Evaluation](screenshot/Lab01_screenshots/lab01_evaluation.png)
![Evaluation chart](screenshot/Lab01_screenshots/lab01_evaluation%20chart.png)

### Testing with new sentences
![New sentence](screenshot/Lab01_screenshots/lab01_new_sentence.png)

## Observations
(write here)

## Learning Outcomes
(write here)
