# Comment Category Prediction Challenge

This repository contains my work for the **Comment Category Prediction Challenge**, which was completed as part of the **Machine Learning Practice (MLP)** course under the **IITM BS Degree Program in Data Science and Applications**, where it received highest S project grade after rigorous two rounds of VIVA.

## Overview
In this competition, I analyzed a dataset containing information about short textual entries submitted to an online discussion system. The dataset includes the content of each entry, engagement signals from other users, and outputs from automated analysis components. 

My goal was to use this information to predict how each entry was ultimately categorized by the system under the contraint of limited allowed libraries. The predictive models I built aimed to accurately determine the final category (out of four distinct labels) assigned to each comment by uncovering patterns across textual, numerical, and categorical features.

## Dataset Description
The dataset provides insight into how an online platform processes and categorizes user-generated comments. Each record represents a single comment and includes metadata such as interaction feedback, symbolic expressions, topic reference indicators, and internal system signals.

### Data Files
- `train.csv`: The training set, including the target variable `label` along with all feature columns.
- `test.csv`: The test set, containing the same feature columns but excluding the target variable `label`.
- `sample_submission.csv`: A sample submission file provided in the correct format for competition submissions.

### Features
- **comment**: The raw text content of the comment.
- **created_date**: The date and time when the comment was posted.
- **post_id**: A unique identifier linking the comment to a discussion thread or parent post.
- **emoticon_[1,2,3]**: Indicators for the presence of symbols from internal emoticon groups.
- **upvote / downvote**: Number of positive and negative reactions received by the comment.
- **if_1 / if_2**: Internal features hidden by the platform.
- **race / religion / gender / disability**: Indicators showing whether the system detected references to specific identities or topics.
- **label**: The final category assigned to the comment by the platform (Target Variable, taking 4 distinct values).

## My Approach

### 1. Exploratory Data Analysis (EDA)
I started by exploring the dataset to understand the distribution of the 4 target classes and the missing values present in categorical columns (`race`, `religion`, `gender`) and the text column (`comment`). 

### 2. Feature Engineering
I extracted rich information from the available columns to give the models a better understanding of the data:
- **Temporal Features**: I converted `created_date` to datetime format to extract `year`, `month`, `day`, `hour`, `minute`, `day_of_week`, and a binary `is_weekend` flag. I also applied sine/cosine transformations to `hour` and `month` to capture cyclical patterns.
- **Textual Metadata Features**: I generated several statistical properties from the raw text, including `char_count`, `word_count`, `unique_word_count`, `mean_word_length`, `punctuation_count`, `exclaim_count`, `question_count`, `caps_ratio`, and `avg_sentence_len`.
- **Domain-Specific Features**: I created a `toxic_word_count` feature based on a custom dictionary of negative/toxic words.
- **TF-IDF Vectorization**: I cleaned the text by removing URLs and non-alphabetic characters, converting everything to lowercase. I then generated both word-level and character-level TF-IDF features to capture n-gram occurrences.

### 3. Data Preprocessing
- Filled missing categorical values (`race`, `religion`, `gender`) with 'unknown' and applied Label Encoding.
- Handled missing numeric/boolean values appropriately so the machine learning algorithms could process them without errors.

### 4. Modeling
I leveraged robust tree-based models and ensemble techniques for the multiclass classification:
- **XGBoost (Extreme Gradient Boosting)**
- **LightGBM**
- **Voting Classifier**: I utilized a voting mechanism to combine the predictions of the individual models to achieve better generalization and accuracy on the unseen test data.

## Repository Structure
- `notebook.ipynb`: My main Jupyter Notebook containing EDA, feature engineering, text preprocessing pipelines, and the trained models.
- `README.md`: Project overview and methodology.

## Conclusion
This project allowed me to apply my analytical and modeling skills to a real-world NLP and tabular data problem. By combining traditional metadata features with TF-IDF text vectors and custom linguistic engineering, I was able to build a robust classification pipeline to predict comment categories effectively.
