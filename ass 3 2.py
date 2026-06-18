import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error
california = fetch_california_housing(as_frame=True)
df = california.frame.iloc[:500, :]  
print("Missing Values:")
print(df.isnull().sum())
X = df.drop(labels="MedHouseVal", axis=1)
y = df["MedHouseVal"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
model = KNeighborsRegressor(n_neighbors=3)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
print("\nPredicted Prices:")
print(y_pred[:5])
print("\nActual Prices:")
print(list(y_test[:5]))
mse = mean_squared_error(y_test, y_pred)
print("\nMean Squared Error:", mse)
new_property = pd.DataFrame({
    "MedInc": [4.5],
    "HouseAge": [25.0],
    "AveRooms": [5.5],
    "AveBedrms": [1.0],
    "Population": [1200.0],
    "AveOccup": [2.8],
    "Latitude": [34.0],
    "Longitude": [-118.0]})
new_property_scaled = scaler.transform(new_property)
predicted_price = model.predict(new_property_scaled)
print("\nPredicted House Value:", predicted_price[0])