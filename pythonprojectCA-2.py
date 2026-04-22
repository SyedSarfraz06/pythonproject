# ===============================
# 1. IMPORT LIBRARIES
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

# ===============================
# 2. LOAD DATASET
# ===============================
df = pd.read_excel(r'C:\Users\syeds\Downloads\students_dataset.xlsx')
print(df.head())
print(df.info())
print(df.describe())

# ===============================
# 3. DATA CLEANING
# ===============================
print(df.isnull().sum())
df.dropna(inplace=True)

# ===============================
# 4. EDA (EXPLORATORY DATA ANALYSIS)
# ===============================

plt.figure()
sns.histplot(df['CGPA'], kde=True)
plt.title('CGPA Distribution')
plt.show()

plt.figure()
sns.scatterplot(x='Attendance (%)', y='CGPA', data=df)
plt.title('Attendance vs CGPA')
plt.show()

plt.figure()
sns.countplot(x='Gender', data=df)
plt.title('Gender Distribution')
plt.show()

plt.figure()
sns.countplot(x='Course', data=df)
plt.xticks(rotation=45)
plt.title('Course Distribution')
plt.show()

plt.figure()
sns.boxplot(x='Course', y='CGPA', data=df)
plt.xticks(rotation=45)
plt.title('CGPA by Course')
plt.show()

plt.figure()
sns.countplot(x='Placement_Status', data=df)
plt.title('Placement Status')
plt.show()

plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title('Correlation Matrix')
plt.show()

plt.figure()
sns.histplot(df['Age'], kde=True)
plt.title('Age Distribution')
plt.show()

plt.figure()
sns.histplot(df['Attendance (%)'], kde=True)
plt.title('Attendance Distribution')
plt.show()

# ===============================
# 5. STATISTICAL TEST (Z-TEST)
# ===============================

sample = df['CGPA']
mean = sample.mean()
std = sample.std()
n = len(sample)

pop_mean = 7

z = (mean - pop_mean) / (std / np.sqrt(n))
p_value = stats.norm.sf(abs(z)) * 2

print("Z-Score:", z)
print("P-Value:", p_value)

# ===============================
# 6. MACHINE LEARNING
# ===============================

# Encode categorical data

# ===============================
# 6A. LINEAR REGRESSION (Predict CGPA)
# ===============================

X_reg = df_encoded.drop('CGPA', axis=1)
y_reg = df_encoded['CGPA']

X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# Scaling
scaler_reg = StandardScaler()
X_train = scaler_reg.fit_transform(X_train)
X_test = scaler_reg.transform(X_test)

model_lr = LinearRegression()
model_lr.fit(X_train, y_train)

y_pred = model_lr.predict(X_test)

print("MSE:", mean_squared_error(y_test, y_pred))



# ===============================
# END
# ===============================
