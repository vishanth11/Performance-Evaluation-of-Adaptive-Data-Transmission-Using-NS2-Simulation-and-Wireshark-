# Performance Evaluation of Adaptive Data Transmission
# Reference: Wireshark Packet Analysis + Machine Learning

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler


np.random.seed(42)

samples = 1500

data = pd.DataFrame({

    "packet_size": np.random.randint(50,1500,samples),
    "signal_strength": np.random.uniform(-90,-30,samples),
    "channel": np.random.randint(1,12,samples),
    "latency": np.random.uniform(1,200,samples),
    "bandwidth": np.random.uniform(1,100,samples)

})

# traffic class (normal / congested)

data["traffic_state"] = np.where(data["packet_size"] > 900,1,0)




Q1 = data["packet_size"].quantile(0.25)
Q3 = data["packet_size"].quantile(0.75)

IQR = Q3 - Q1

data = data[
    (data["packet_size"] >= Q1 - 1.5*IQR) &
    (data["packet_size"] <= Q3 + 1.5*IQR)
]



X = data.drop("traffic_state",axis=1)
y = data["traffic_state"]

# scaling

scaler = StandardScaler()
X = scaler.fit_transform(X)

# train test split

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.3,random_state=42
)




model = RandomForestClassifier(
    n_estimators=120,
    random_state=42
)

model.fit(X_train,y_train)

pred = model.predict(X_test)




accuracy = accuracy_score(y_test,pred)

print("Model Accuracy:",accuracy)

print("\nClassification Report\n")

print(classification_report(y_test,pred))




cm = confusion_matrix(y_test,pred)

plt.figure(figsize=(6,4))

sns.heatmap(cm,
            annot=True,
            fmt="d",
            cmap="Blues")

plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()



plt.figure(figsize=(7,5))

sns.heatmap(
    data.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Feature Correlation Heatmap")

plt.show()



pivot = pd.pivot_table(
    data,
    values="packet_size",
    index="channel",
    columns="traffic_state",
    aggfunc=np.mean
)

plt.figure(figsize=(6,4))

sns.heatmap(
    pivot,
    cmap="viridis",
    annot=True
)

plt.title("Network Traffic Intensity Heatmap")

plt.show()





importance = model.feature_importances_

features = data.drop("traffic_state",axis=1).columns

plt.figure(figsize=(7,4))

plt.bar(features,importance)

plt.title("Feature Importance")

plt.ylabel("Importance Score")

plt.show()




def adaptive_transmission(packet,latency):

    if packet > 1000 or latency > 150:
        return "Reduce Transmission Rate"

    elif packet > 600:
        return "Moderate Transmission"

    else:
        return "Increase Transmission"


data["adaptive_decision"] = data.apply(
    lambda row: adaptive_transmission(
        row["packet_size"],
        row["latency"]
    ),
    axis=1
)



plt.figure(figsize=(6,4))

sns.countplot(
    x=data["adaptive_decision"]
)

plt.title("Adaptive Transmission Decisions")

plt.xticks(rotation=20)

plt.show()