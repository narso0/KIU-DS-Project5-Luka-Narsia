from Task1 import X_scaled, y, X, df
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix, roc_curve
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

#separator to distinguish from task 1 output
print("\n" + "="*30)
print("task 2: model implementation")
print("="*30)

#part A: classification
print("part a: classification")

#split 80/20
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

print(f"train size: {X_train.shape}")
print(f"test size: {X_test.shape}")

#1 logistic regression
print("1)logistic regression")
lr = LogisticRegression(random_state=42)
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)
print(f"accuracy: {accuracy_score(y_test, pred_lr):.4f}")

#confusion matrix (required)
print("confusion matrix (log reg):")
print(confusion_matrix(y_test, pred_lr))

#2 decision tree
print("2)decision tree")
dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)
print(f"accuracy: {accuracy_score(y_test, pred_dt):.4f}")

#3 random forest
print("3)random forest")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)
probs_rf = rf.predict_proba(X_test)[:, 1]

print("rf results:")
print(f"acc: {accuracy_score(y_test, pred_rf):.4f}")
print(f"roc-auc: {roc_auc_score(y_test, probs_rf):.4f}")
print("classification report:")
print(classification_report(y_test, pred_rf))

#roc curve (required)
print("plotting roc curve->")
fpr, tpr, thresholds = roc_curve(y_test, probs_rf)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'Random Forest (AUC = {roc_auc_score(y_test, probs_rf):.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('false positive rate')
plt.ylabel('true positive rate')
plt.title('roc curve')
plt.legend()
plt.show()

#feature importance
print("checking importance:")
feats = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(feats.head(5))

#part B: clustering
print("\npart b: clustering")

#1)K-Means
print("1)k-means clustering")
#using elbow method
print("testing k 2-10->")
inertias = []
sil_scores = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

#plotting
print("showing elbow plot")
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(k_range, inertias, 'bx-')
plt.title('elbow')
plt.subplot(1, 2, 2)
plt.plot(k_range, sil_scores, 'rx-')
plt.title('silhouette')
plt.show()

#applying best k
print("fitting k=4")
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

#2)Alternative: Hierarchical Clustering (Replaces DBSCAN)
#DBSCAN was failing (0 clusters), so we use Hierarchical as allowed by rubric
print("2)alternative: hierarchical clustering")
hc = AgglomerativeClustering(n_clusters=4)
hc_labels = hc.fit_predict(X_scaled)
print(f"hierarchical found {len(set(hc_labels))} clusters")

#visualize
print("pca viz->")
pca = PCA(n_components=2)
comps = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=comps[:,0], y=comps[:,1], hue=clusters, palette='viridis')
plt.title('segments (pca)')
plt.show()

print("task 2 done")