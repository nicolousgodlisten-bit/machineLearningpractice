#Mini step by step process of titanic dataset analysis and model building
#Step 1: imports...
#Step 2: where is the data... 
#Step 3: knowing the data by collums rows and missing values....
#Step 4: classfying dat interm of features and target variable...
#Step 5: copiyng in term of x and y
#Step 6: leakage reducing by using median , mode etc...
#Step 7: filling gaps in the data and also mapping...
#step 8: data spliting into train and test set...
#Step 9: model building using random forest classifier...
#Step 10: model evaluation using accuracy score and classification report...
#Step 11: model prediction on test data and saving the results in csv file...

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
print ("Missing values in training data :\n", train_df.isnull().sum())

#Step: 4
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
target = ['Survived']

#Step: 5
X = train_df[features].copy()
y = train_df[target].copy()
test_X = test_df[features].copy()

#step: 6
age_median = X['Age'].median()
fare_median = X['Fare'].median()
embarked_mode = X['Embarked'].mode()[0]

#Step 7
for df in (X, test_X):
    df['Age'] = df['Age'].fillna(age_median)
    df['Fare'] = df['Fare'].fillna(fare_median)
    df['Embarked'] = df['Embarked'].fillna(embarked_mode)

    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

print ('missing vallues after filling up:\n',X.isnull().sum())
print ('missing vallues after filling in in test set:\n',test_X.isnull().sum())

#step: 8
from sklearn.model_selection import train_test_split 
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size = 0.2,
    random_state = 42,stratify = y
)
#Step: 9
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
    
model.fit(X_train, y_train.values.ravel())

#Step : 10
from sklearn.metrics import accuracy_score, classification_report

val_preds = model.predict(X_val)
val_accuracy = accuracy_score(y_val, val_preds)

print(f"Validation accuracy:{val_accuracy:4f}({val_accuracy* 100:2f})")
print(classification_report(y_val ,val_preds))

#Step: 11
test_preds = model.predict(test_X)
submission_df = pd.DataFrame({
    'PassengerId' : test_df['PassengerId'],
    'Survived' : test_preds})

Submission_path = BASE_DIR/"submission.csv"
submission_df.to_csv(Submission_path, index=False)
print ("kesho nitasoma na kuyrudia code imeshindikana lakini kesho S")