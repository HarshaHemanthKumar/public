# 2. DATA CLEANING AND PREPROCESSING USING PANDAS
import warnings
# Suppress deprecation warnings from internal library calls to keep output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

data={
"Customer_ID":[101,102,103,103,104,105,106,107],
"Age":[25,np.nan,35,35,42,29,150,31],
"Gender":["Male","female","Male","Male","FEMALE","Female","Male","female"],
"Income":[30000,45000,50000,50000,np.nan,38000,60000,42000],
"Category":["Electronics"," electronics ","Furniture","Furniture","FURNITURE","Electronics","electronics","Furniture"],
"Transaction_Value":[1200,2500,5000,5000,3200,1800,7000,2700]}
df=pd.DataFrame(data)
print("Missing values before:\n",df.isna().sum())
print("Duplicates:",df.duplicated().sum())

df=df.drop_duplicates()
df["Gender"]=df["Gender"].str.strip().str.title()
df["Category"]=df["Category"].str.strip().str.title()
df["Age"]=df["Age"].fillna(df["Age"].median())
df["Income"]=df["Income"].fillna(df["Income"].median())
df.loc[(df["Age"]<18)|(df["Age"]>100),"Age"]=np.nan
df["Age"]=df["Age"].fillna(df["Age"].median())

df=pd.get_dummies(df,columns=["Gender","Category"],drop_first=True)
scaler=StandardScaler()
cols=["Age","Income","Transaction_Value"]
df[cols]=scaler.fit_transform(df[cols])

print("\nCleaned data:\n",df)
print("\nMissing values after:\n",df.isna().sum())
df.to_csv("cleaned_business_dataset.csv",index=False)
