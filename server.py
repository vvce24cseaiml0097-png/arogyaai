import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_curve,
                             precision_score, recall_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("diabetes.csv").dropna()
RISK = ("BMI Age Sex GenHlth PhysHlth MentHlth HighBP HighChol Smoker Stroke "
        "HeartDiseaseorAttack PhysActivity Fruits Veggies HvyAlcoholConsump DiffWalk").split()
REG = ("Age Sex GenHlth PhysHlth MentHlth PhysActivity Fruits "
       "Veggies Smoker HighBP HighChol DiffWalk").split()
GRP = "BMI Age GenHlth PhysHlth MentHlth PhysActivity Fruits Veggies".split()
y = df["Diabetes_binary"]
print("Training models, please wait...")
tr, temp = train_test_split(df, test_size=0.4, stratify=y, random_state=42)
va, te = train_test_split(temp, test_size=0.5, stratify=temp["Diabetes_binary"], random_state=42)
clf = HistGradientBoostingClassifier(random_state=42).fit(tr[RISK], tr["Diabetes_binary"])
p, r, t = precision_recall_curve(va["Diabetes_binary"], clf.predict_proba(va[RISK])[:, 1])
cut = float(t[(2 * p * r / (p + r + 1e-9))[:-1].argmax()])
yte = te["Diabetes_binary"]
pred = clf.predict_proba(te[RISK])[:, 1] >= cut
reg = LinearRegression().fit(tr[REG], tr["BMI"])
bmi = reg.predict(te[REG])
mae = float(mean_absolute_error(te.BMI, bmi))

scaler = StandardScaler().fit(df[GRP])
Z = scaler.transform(df[GRP])
km = KMeans(3, n_init=10, random_state=42).fit(Z)
pos = df.index.get_indexer(df.sample(min(900, len(df)), random_state=1).index)
xy = PCA(2, random_state=42).fit(Z).transform(Z[pos])
g = df.assign(g=km.labels_).groupby("g")

stats = {
    "records": len(df), "positive": float(y.mean()), "meanBMI": float(df.BMI.mean()),
    "precision": precision_score(yte, pred), "recall": recall_score(yte, pred),
    "f1": f1_score(yte, pred), "cm": confusion_matrix(yte, pred).tolist(),
    "mae": mae, "rmse": mean_squared_error(te.BMI, bmi) ** 0.5,
    "silhouette": float(silhouette_score(Z, km.labels_, sample_size=min(5000, len(df)), random_state=1)),
    "points": [{"x": float(a), "y": float(b), "g": int(c)} for (a, b), c in zip(xy, km.labels_[pos])],
    "groups": g[["BMI", "HighBP", "HighChol", "PhysActivity"]].mean().round(2).to_dict("records"),
    "sizes": g.size().tolist(),
    "ageRate": df.groupby("Age")["Diabetes_binary"].mean().round(3).to_dict(),
}
actual, predicted = calibration_curve(yte, clf.predict_proba(te[RISK])[:, 1], n_bins=10, strategy="quantile")
stats["calibration"] = [[float(p), float(a)] for p, a in zip(predicted, actual)]
app = FastAPI()


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/api/stats")
def get_stats():
    return stats


def chance(d):
    return float(clf.predict_proba(pd.DataFrame([d])[RISK])[0, 1])


@app.post("/api/diabetes")
def diabetes(d: dict[str, float]):
    prob = chance(d)
    whatif = [["BMI 2 points lower", chance({**d, "BMI": d["BMI"] - 2})],
              ["Physically active", chance({**d, "PhysActivity": 1})],
              ["Without high blood pressure", chance({**d, "HighBP": 0})]]
    return {"probability": prob, "flag": prob >= cut, "whatif": whatif}


@app.post("/api/bmi")
def predict_bmi(d: dict[str, float]):
    return {"bmi": float(reg.predict(pd.DataFrame([d])[REG])[0]), "mae": mae}


@app.post("/api/group")
def group(d: dict[str, float]):
    X = pd.DataFrame([d])[GRP]
    return {"group": "ABC"[int(km.predict(scaler.transform(X))[0])]}


uvicorn.run(app, host="127.0.0.1", port=8000)
