# train_model.py
import json

import joblib
from sklearn.linear_model import LinearRegression

# (아주 단순한) y = x1*2 + x2*3 + 1  관계를 갖는 더미 데이터
X = [
    [0, 0],
    [1, 0],
    [0, 1],
    [2, 1],
    [3, 2],
    [5, 1],
    [1.5, 2.5],
]
y = [1, 3, 4, 8, 12, 12, 10.5]

model = LinearRegression().fit(X, y)
joblib.dump(model, "model.pkl")

with open("model_meta.json", "w") as f:
    json.dump(
        {
            "algo": "sklearn.linear_model.LinearRegression",
            "features": ["x1", "x2"],
            "version": "0.1.0",
        },
        f,
    )

print("✅ model.pkl 저장 완료")
