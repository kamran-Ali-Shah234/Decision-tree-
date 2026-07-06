#===============================
#IMPORTING LIBRARIES============
#===============================
import sklearn
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
#=================================
#LOADING AND SLITTING=============
#=================================
data=load_iris()
x=data.data
y=data.target
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
#===============================
#CREATING A DT==================
#===============================
model=DecisionTreeClassifier(max_depth=5,criterion='entropy')
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
acc=metrics.accuracy_score(y_test,y_pred)
print("accuracy:",acc)
