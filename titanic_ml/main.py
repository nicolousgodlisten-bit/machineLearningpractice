from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
train_df = pd.read_csv(BASE_DIR / "train.csv")
test_df = pd.read_csv(BASE_DIR / "test.csv")

print ("Train data:", train_df.shape)
print ("test data:", test_df.shape)
print ("Missing values in train data :\n", train_df.isnull().sum())