import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle
import zipfile
import os

print("Loading data...")
df = pd.read_csv('data/processed/credit-score.csv', index_col=['ID', 'Customer_ID'])

print("Preprocessing data...")
# Drop unused columns
cols_to_drop = ['Occupation', 'Monthly_Inhand_Salary', 'Interest_Rate', 'Type_of_Loan', 'Delay_from_due_date',
                'Changed_Credit_Limit', 'Num_Credit_Inquiries', 'Credit_Mix', 'Amount_invested_monthly',
                'Monthly_Balance', 'Num_of_Loan', 'Outstanding_Debt', 'Not_Specified', 'Month']
df.drop(columns=cols_to_drop, inplace=True, errors='ignore')

# Get dummies
df = pd.get_dummies(df, drop_first=True)

# Split features and target
y = df.Credit_Score
x = df.drop(columns='Credit_Score')

print("Applying MinMaxScaler...")
scaler = MinMaxScaler()
scaler.fit(x)
scaled_values = scaler.transform(x)
x.loc[:,:] = scaled_values

print("Splitting dataset...")
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.30, shuffle=True, stratify=y, random_state=43)

print("Training Random Forest model...")
model = RandomForestClassifier(random_state=43)
model.fit(x_train, y_train)

print("Exporting models...")
os.makedirs('models', exist_ok=True)

# Save scaler
pickle.dump(scaler, open('models/scaler.obj', 'wb'))
with zipfile.ZipFile('models/scaler.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('models/scaler.obj', arcname='scaler.obj')

# Save model
pickle.dump(model, open('models/model.obj', 'wb'))
with zipfile.ZipFile('models/model.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('models/model.obj', arcname='model.obj')

print("Models successfully retrained and saved!")
