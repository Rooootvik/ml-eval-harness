"""Bug: the scaler sees held-out rows before the split."""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42

X, y = load_breast_cancer(return_X_y=True)
scaler = StandardScaler()
X = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
X_train_scaled, X_test_scaled = X_train, X_test
model = LogisticRegression(max_iter=1000).fit(X_train_scaled, y_train)
print(model.score(X_test_scaled, y_test))
