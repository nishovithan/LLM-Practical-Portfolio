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
(Logistic regression achieved an accuracy of 71.33%, while LinearSVC achieved 67.33%. Logistic Regression performed better. The difference is only 4%, which is not a large gap given that there were only 150 test sentences.

The confusion matrix shows that the model correctly classified 50 negative and 57 positive sentences, but misclassified 23 negative sentences as positive and 20 positive sentences as negative. The negative class was slightly harder for the model to classify correctly.

In the word-frequency charts, the most frequent positive words were [positive chart words] and the most frequent negative words were [negative chart words]. Some words may appear in both because the same words can be used in different contexts with different sentiments.

During preprocessing I noticed that text was cleaned and converted into numerical features. Special characters and unnecessary text were removed, and numbers and hyphenated words were handled during tokenization.

When I tested new sentences, the model predicted [positive/negative] for "[first sentence]" and [positive/negative] for "[second sentence]". The predictions depend on the actual meaning of the sentences and may sometimes be incorrect because the model cannot fully understand context.

One limitation of Bag-of-Words is that it ignores word order and context. For example, it may treat "good" and "not good" similarly because it does not understand how the word "not" changes the meaning.

Challenges: I faced text preprocessing and model evaluation errors, which I solved by checking the code, correcting the preprocessing steps and running the model again.)

## Learning Outcomes
(## Learning Outcomes

- I learned how to preprocess text data by removing unnecessary characters and converting text into numerical features using Bag-of-Words.
- I understood the difference between fit_transform and transform because fit_transform learns the vocabulary from training data, while transform uses the same vocabulary to convert test data.
- I learned to interpret accuracy, precision, recall, F1-score and the confusion matrix, where accuracy measures overall correctness, precision measures correct positive predictions, recall measures how many actual positive cases are identified, and F1-score balances precision and recall.
- I learned how to train, evaluate and compare different machine learning models, such as Logistic Regression and LinearSVC, to identify the better-performing model.)
