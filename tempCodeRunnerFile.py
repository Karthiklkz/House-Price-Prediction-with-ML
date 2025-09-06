import pandas as pd 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt 
import seaborn as sns

# Optional: Enable new behavior in pandas to avoid future warnings
pd.set_option('future.no_silent_downcasting', True)

# Load dataset from CSV file
df = pd.read_csv('Housing.csv')

# Convert categorical yes/no columns to numeric (1 = yes, 0 = no)
list1 = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
df[list1] = df[list1].replace({'yes': 1, 'no': 0})

# Encode furnishing status into numeric values
# furnished=1, semi-furnished=2, unfurnished=3
df['furnishingstatus'] = df['furnishingstatus'].replace({
    'furnished': 1, 
    'semi-furnished': 2, 
    'unfurnished': 3
})

# Normalize/scale numerical columns (price and area) using StandardScaler
# Scaling helps in regression by putting all features on similar scale
scaler = StandardScaler()
list2 = ['price', 'area']
df[list2] = scaler.fit_transform(df[list2])

# Generate correlation matrix (to see relationships between variables)
core = df.corr()

# Plot heatmap for correlations
plt.figure(figsize=(10,10))  # Set figure size
sns.heatmap(core, annot=True, cmap='coolwarm')  # Show correlation values
# Plot histogram for each feature (distribution of data)
df.hist(figsize=(10,10), bins=10)

# plt.show()  # Uncomment this to actually display plots

# ------------------- MACHINE LEARNING PART -------------------

# Separate independent variables (features) into X and dependent variable (target) into y
x = df.drop('price', axis=1)   # All columns except 'price'
y = df['price']                # Target variable is 'price'

# Split dataset into training set (80%) and testing set (20%)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Initialize Linear Regression model
lr = LinearRegression()

# Train (fit) the model on training data
lr.fit(x_train, y_train)

# Predict house prices on test data
y_predict = lr.predict(x_test)

# Evaluate accuracy using R² score (coefficient of determination)
# R² shows how well features explain the target variable
lr_accuracy = r2_score(y_test, y_predict) * 100

# Print accuracy in percentage
print("Linear Regression Accuracy (R² Score):", lr_accuracy)
