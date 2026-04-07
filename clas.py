import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.cluster import KMeans
df=pd.read_csv("C:/Users/EC1003/Downloads/ds/data.csv")
x=df.drop("passed",axis=1)
y=df["passed"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
model1=RandomForestClassifier()
model1.fit(x_train,y_train)
y_pred=model1.predict(x_test)
print("Model Accuracy: ",accuracy_score(y_test,y_pred))
model2=LinearRegression()
model2.fit(x_train,y_train)
y_pred1=model2.predict(x_test)
print("Mean Squared Error: ",mean_squared_error(y_test,y_pred1))
model3=KMeans(n_clusters=3)
model3.fit(x)
df["cluster"]=model3.labels_
print(df.head())