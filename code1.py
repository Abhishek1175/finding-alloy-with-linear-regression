import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from google.colab import files
uploaded = files.upload()
df = pd.read_csv("steel_strength.csv")
import statistics
#performing exploratory data analysis
outliers = []
def find_outliers(df):
  
  random_data_std =statistics.stdev(df["elongation"])
  random_data_mean = statistics.mean(df["elongation"])

  outlier_cut_off = random_data_std*3
  lower_limit = random_data_mean - outlier_cut_off
  upper_limit = random_data_mean + outlier_cut_off

  for e in df["elongation"]:
    if e > upper_limit or e < lower_limit:
      outliers.append(e)
  return outliers

print(outliers)

df["elongation"].fillna(df["elongation"].mean())
# dividing the data into training data and in to testing data
X = df.drop(["yield strength","tensile strength" , "elongation","formula"],axis = 1)
y = df["yield strength"]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2 , random_state = 42)
print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)
model_1 = LinearRegression()
model_1.fit(X_train,y_train)
y_pred = model_1.predict(X_test)
mae = mean_squared_error(y_test,y_pred)
print(mae)
score = r2_score(y_pred,y_test)
print(score)

