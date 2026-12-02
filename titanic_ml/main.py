#Mini step by step process of titanic dataset analysis and model building
#Step 1: imports...
#Step 2: where is the data... 
#Step 3: knowing the data by collums rows and missing values....
#Step 4: classfying dat interm of features and target variable...
#Step 5: copiyng in term of x and y
#Step 6: leakage reducing by using median , mode etc...
#Step 7: filling gaps in the data and also mapping...

#Step: 1
from pathlib import Path
import pandas as pd

#Step: 2
BASE_DIR = Path(__file__).resolve().parent
train_df = pd.read_csv(BASE_DIR/"train.csv")
test_df = pd.read_csv(BASE_DIR/"test.csv") 

#Step: 3
print ("Training data :", train_df.shape)
print ("Testing data :", test_df.shape)
print ("Missing values in training data :", train_df.isnull().sum().sum())

#Step: 4

features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
target = ['Survived']

#Step: 5
X = train_df[features].copy()
y = train_df[target].copy()
test_X = test_df[features].copy()
