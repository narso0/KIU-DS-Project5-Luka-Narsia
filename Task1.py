import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

#load the dataset
#make sure you ran the generator script first
df = pd.read_csv('customer_data.csv')

print("data loaded succesfully")
print(f"shape: {df.shape}")

#part A: data loading & exploration

print("part A: exploration")

#basic info
print("basic info:")
print(df.info())

print("first few rows:")
print(df.head())

#summary
print("statistical summary:")
print(df.describe())

#missing values
print("missing values per column:")
print(df.isnull().sum())

#check target variable
print("churn distribution:")
print(df['Churned'].value_counts())

#part B: exploratory analysis

print("part B: visualizatoin")

#distribution analysis
print("plotting satisfaction score->")
plt.figure(figsize=(8, 5))
sns.histplot(df['Satisfaction_Score'], kde=True)
plt.title('satisfaction score dist')
plt.show()

#relationship analysis
print("generating correlation heatmap->")
plt.figure(figsize=(10, 8))
#only numbers for correlation
num_cols = df.select_dtypes(include=[np.number]).columns
sns.heatmap(df[num_cols].corr(), cmap='coolwarm', annot=False)
plt.title('correlation matrix')
plt.show()

#categorical analysis
print("checking membership vs churn->")
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Membership_Type', hue='Churned')
plt.title('churn by membership')
plt.show()

print("key insights:")
print("- satisfaction seems normaly distributed")
print("- some correlations visible in heatmap")
print("- membership type affects churn rate")

#part C: data preprocessing

print("part C: preprocessing")

#1)handle missing values
print("1)handling missing vals")

#fill numeric nan with mean/median
print("filling missing columns")
df['Email_Open_Rate'] = df['Email_Open_Rate'].fillna(df['Email_Open_Rate'].mean())
df['NPS'] = df['NPS'].fillna(df['NPS'].median())
df['Satisfaction_Score'] = df['Satisfaction_Score'].fillna(df['Satisfaction_Score'].mean())

print(f"missing values remaining: {df.isnull().sum().sum()}")

#2)feature selection
print("2)removing unneccesary columns")

#remove id
if 'Customer_ID' in df.columns:
    df = df.drop('Customer_ID', axis=1)

#remove leakage variable (anu risk score)
if 'Churn_Risk_Score' in df.columns:
    df = df.drop('Churn_Risk_Score', axis=1)

print("dropped ID and risk score")

#3)encode categorical variables
print("3)encoding categoricals")

cols_to_encode = ['Gender', 'Education', 'Location_Type', 'Membership_Type',
                  'Payment_Method', 'Favorite_Category']

print(f"one-hot encoding: {cols_to_encode}")
df = pd.get_dummies(df, columns=cols_to_encode, drop_first=True)

print(f"new shape: {df.shape}")

#4)feature scaling
print("4)scaling features")

#separate x and y
y = df['Churned']
X = df.drop('Churned', axis=1)

scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

print("scaling done with standardscaler")
print("task 1 done")