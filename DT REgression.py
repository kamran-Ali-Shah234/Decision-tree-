#===============================
#IMPORTING LIBRARIES============
#===============================
import sklearn
from sklearn.datasets import load_diabetes
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
#=================================
#LOADING AND SLITTING=============
#=================================
data=load_diabetes()
x=data.data
y=data.target
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)
#==================================
#CREATING DECISION TREE============
#==================================
model=DecisionTreeRegressor(max_depth=5,random_state=42)
#============================
#TRAINING MODE===============
#============================
model.fit(x_train,y_train)
#============================
#MODEL EVULATION=============
#============================
y_pred=model.predict(x_test)
print("R2:",metrics.r2_score(y_test,y_pred))
print("MSE:",metrics.mean_squared_error(y_test,y_pred))