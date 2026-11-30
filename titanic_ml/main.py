from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
train_df = pd.read_csv(BASE_DIR/"train.csv")
test_df = pd.read_csv(BASE_DIR/"test.csv")

print ("training data:", train_df.shape)
print ("testing data:", test_df.shape)
print ("missing values in training data:\n", train_df.isnull().sum())
print ("3 trail")
