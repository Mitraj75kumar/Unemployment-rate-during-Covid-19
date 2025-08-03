import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Load dataset from specified path
try:
    file_path = r'C:\Users\mitra\Downloads\Employee\Employee.csv'  # Assuming CSV format
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully from local path!")
    
except FileNotFoundError:
    print(f"Error: File not found at {file_path}")
    print("Please verify the path or check the file exists.")
    print("As a fallback, we'll use sample employee data.")
    
    # Create sample employee data
    data = {
        'Age': np.random.randint(22, 65, 100),
        'Gender': np.random.choice(['Male', 'Female'], 100),
        'Education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 100),
        'Department': np.random.choice(['HR', 'IT', 'Finance', 'Marketing', 'Operations'], 100),
        'Position': np.random.choice(['Junior', 'Mid', 'Senior', 'Manager', 'Director'], 100),
        'Salary': np.random.randint(30000, 150000, 100),
        'YearsAtCompany': np.random.randint(1, 20, 100),
        'PerformanceRating': np.random.choice([1, 2, 3, 4, 5], 100),
        'Attrition': np.random.choice(['Yes', 'No'], 100)
    }
    df = pd.DataFrame(data)
    print("Using sample employee data instead.")

# Data Exploration
print("\n=== Data Overview ===")
print(f"Dataset Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())

print("\nData Information:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe(include='all'))

# Data Cleaning
print("\n=== Data Cleaning ===")
print("Missing Values Before Cleaning:")
print(df.isnull().sum())

# Handle missing values (simple imputation for demonstration)
for col in df.select_dtypes(include=['int64', 'float64']).columns:
    df[col].fillna(df[col].median(), inplace=True)
    
for col in df.select_dtypes(include=['object']).columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Feature Engineering
print("\n=== Feature Engineering ===")
df['SalaryCategory'] = pd.cut(df['Salary'],
                             bins=[0, 50000, 80000, 120000, float('inf')],
                             labels=['Low', 'Medium', 'High', 'Very High'])

df['ExperienceLevel'] = pd.cut(df['YearsAtCompany'],
                              bins=[0, 3, 7, 15, float('inf')],
                              labels=['Entry', 'Mid', 'Experienced', 'Veteran'])

# Visualization
print("\n=== Data Visualization ===")
plt.figure(figsize=(15, 10))

# 1. Attrition Distribution
plt.subplot(2, 2, 1)
sns.countplot(x='Attrition', data=df)
plt.title('Employee Attrition Distribution')

# 2. Salary Distribution by Department
plt.subplot(2, 2, 2)
sns.boxplot(x='Department', y='Salary', data=df)
plt.title('Salary Distribution by Department')
plt.xticks(rotation=45)

# 3. Performance Rating by Position
plt.subplot(2, 2, 3)
sns.barplot(x='Position', y='PerformanceRating', data=df, ci=None)
plt.title('Average Performance Rating by Position')
plt.xticks(rotation=45)

# 4. Age Distribution
plt.subplot(2, 2, 4)
sns.histplot(df['Age'], bins=20, kde=True)
plt.title('Age Distribution of Employees')

plt.tight_layout()
plt.show()

# Correlation Analysis
plt.figure(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Matrix of Numerical Features')
plt.show()

# Predictive Modeling: Attrition Prediction
print("\n=== Predictive Modeling: Attrition Prediction ===")

# Encode categorical variables
label_encoders = {}
for col in df.select_dtypes(include=['object', 'category']).columns:
    if col != 'Attrition':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

# Prepare features and target
X = df.drop(['Attrition', 'SalaryCategory', 'ExperienceLevel'], axis=1)
y = df['Attrition'].map({'Yes': 1, 'No': 0})  # Convert to binary

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Feature Importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance for Attrition Prediction:")
print(feature_importance)

# Visualize Feature Importance
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance)
plt.title('Feature Importance for Attrition Prediction')
plt.tight_layout()
plt.show()

# Save cleaned data and results
output_path = r'C:\Users\mitra\Downloads\Employee\Employee_Analysis_Results.csv'
df.to_csv(output_path, index=False)
print(f"\nAnalysis complete. Results saved to {output_path}")