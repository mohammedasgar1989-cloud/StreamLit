from sklearn.ensemble import RandomForestRegressor
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
df = pd.read_csv("Housing.csv")
X = df.drop("price", axis=1)
Y = df["price"]
cat_col = df.select_dtypes(include="object").columns
df = pd.get_dummies(df, columns=cat_col, dtype=int)

print(df.head())
# X_train, X_test, Y_train,Y_test =train_test_split(X,Y,test_size=0.2,random_state=42)
# model = RandomForestRegressor(random_state=42,n_estimators=100,max_depth=5)
# model.fit(X_train,Y_train)
# pred = model.predict(X_test)
# print("MAE ", mean_absolute_error(Y_test,pred))
# print("R2 ", r2_score(Y_test,pred))
# comparison = pd.DataFrame({
#     "Actual": Y_test,
#     "Predicted": pred
# })
# comparison["Error"] = comparison["Actual"] - comparison["Predicted"]
# # print(comparison.head(10))
# train_pred = model.predict(X_train)
# test_pred = model.predict(X_test)

# print("Training R2:", r2_score(Y_train, train_pred))
# print("Testing R2:", r2_score(Y_test, test_pred))

# print("Training MAE:", mean_absolute_error(Y_train, train_pred))
# print("Testing MAE:", mean_absolute_error(Y_test, test_pred))