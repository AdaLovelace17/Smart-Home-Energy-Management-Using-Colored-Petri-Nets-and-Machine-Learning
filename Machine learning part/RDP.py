import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Step 1: Read the CSV file into a DataFrame
df = pd.read_csv(r'C:\Users\Administrator\Downloads\smart_light_data.csv')  # Make sure to replace 'your_data.csv' with your actual file path

# Step 2: Preprocess the Data (convert categorical variables to numeric)
# For categorical columns (MovementState, SwitchState, VoiceCommand, LightState), we will use LabelEncoder
# This will convert the categorical values into numerical values

# Initialize LabelEncoder
label_encoder = LabelEncoder()

# Convert categorical variables to numeric using LabelEncoder
df['MovementState'] = label_encoder.fit_transform(df['MovementState'])
df['SwitchState'] = label_encoder.fit_transform(df['SwitchState'])
df['VoiceCommand'] = label_encoder.fit_transform(df['VoiceCommand'])
df['LightState'] = label_encoder.fit_transform(df['LightState'])

# Step 3: Define the Target Variable (High or Low Energy Consumption)
# You need to define a logic for high or low consumption. For example:
# - If the LightState is ON and MovementState is Detected, we consider it as High consumption (1).
# - Otherwise, Low consumption (0).

# For simplicity, we'll assume 'High' consumption is when LightState is ON and MovementState is Detected
# Otherwise, 'Low' consumption is assumed

df['Consumption'] = df.apply(lambda row: 1 if row['LightState'] == 1 and row['MovementState'] == 1 else 0, axis=1)

# Step 4: Split the data into Features (X) and Target (y)
X = df[['MovementState', 'SwitchState', 'VoiceCommand']]  # Feature columns
y = df['Consumption']  # Target variable (High or Low consumption)

# Step 5: Split the dataset into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Train the Decision Tree Model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 7: Make predictions using the trained model
y_pred = model.predict(X_test)

# Step 8: Evaluate the model (e.g., accuracy)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Example: Using the model to predict energy consumption for new data
new_data = pd.DataFrame({
    'MovementState': [1],  # Example: Detected
    'SwitchState': [1],    # Example: ON
    'VoiceCommand': [1]    # Example: OnCommand
})

new_prediction = model.predict(new_data)
print(f"Predicted Consumption (1 = High, 0 = Low): {new_prediction[0]}")

