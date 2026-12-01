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

Logistic Regression had an accuracy of 71.33% compared to LinearSVC of 67.33%. Therefore Logistic Regression outperformed LinearSVC by a small margin of just 4%. With only 150 test sentences, this is not a major difference.

The confusion matrix indicates that 50 negative and 57 positive sentences were accurately labelled. However 23 negative and 20 positive sentences were incorrectly labelled. Overall, it appears that the negative class was slightly more difficult to analyse.

Common positive terms included: movie, film and good. Common negative terms were: movie, film, bad and just. Interestingly, positive and negative reviews can both include the words movie and film. Furthermore, good was also present in negative reviews; it was used 21 times. Thus simply analysing common terms is not an effective way to distinguish between positive and negative sentences.

Whilst analysing my data, I recognised that the text preprocessing stage stripped out numbers and punctuation. Hyphenated words such as slow-moving were analysed as one word (slowmoving).

Using my model, ‘This movie was absolutely wonderful!’ was labelled as Positive and ‘The food was terrible and boring!’ as Negative. Predictions are dependent on the semantic content of sentences and can on occasion be inaccurate as the model is unable to fully comprehend context.

A drawback of Bag-of-Words is that it does not take into account the sequence of words or context. For instance, it may not recognise that the presence of the word ‘not’ alters the semantic value of ‘good’, and so fail to differentiate between ‘good’ and ‘not good’.

Problems:

I encountered NameErrors (such as when using the undefined variables neg_common, X_train_bow and re). This was due to me analysing cells out of order and/or failing to import required packages. To resolve these issues I ordered my cells appropriately and imported re.

## Learning Outcomes

I have learnt how to preprocess text and then utilise the Bag-of-words method to generate numerical values from text.

I recognised that fit_transform analyses training data and creates a vocabulary. Transform then applies this vocabulary to analyse test data.

I have learnt to analyse accuracy, precision, recall and F1-score. Accuracy reflects general accuracy. Precision displays the proportion of positive predictions that are indeed positive. Recall shows the proportion of positive instances that are successfully recognised. The F1-score is a harmonised version of precision and recall.

I have learnt how to train, assess and contrast various machine learning models including Logistic Regression and LinearSVC. This has enabled me to establish which of these models performs most effectively.
