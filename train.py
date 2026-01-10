#表形式のデータを効率的に操作できる
import pandas as pd
#データ分割用
from sklearn.model_selection import train_test_split
#ロジスティック回帰モデル
from sklearn.linear_model import LogisticRegression
#混同行列を計算する関数。正しく分類できた数や間違えた数を表示
from sklearn.metrics import roc_curve,roc_auc_score
#matplotlib の中の pyplot（グラフ描画モジュール） 。
import matplotlib.pyplot as plt

#CSV読み込み
df=pd.read_csv("train.csv",encoding="cp932",header=0)

#・SibSp/タイタニック号に乗船している兄弟・配偶者の数
#・Parch/タイタニック号に乗船している両親、子供の数
#・Ticket/チケット番号
#・Cabin/キャビンナンバー
#・Embarked/乗船港 S:Southampton, C:Chebourg, Q:Queentown

#性別をmale/femaleに限定
df=df[df["Sex"].isin(["male","female"])]

#家族人数（FamilySize）を作る
df["FamilySize"]=df["SibSp"]+df["Parch"]+1

#===特徴量(X)と目的変数(y)===
X=df[["Age","Fare","Pclass","FamilySize",
      "Embarked","Sex","SibSp","Parch"]]
y=df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

#乗船港（Embarked）列を one-hot 化（ダミー変数化）する
#文字データ（カテゴリ）である Embarked を、0/1の数値列に分解している
X_train=pd.get_dummies(X_train,columns=["Embarked"])

#ダミーを0/1のintにする
dummy_cols=[c for c in X_train.columns if c.startswith("Embarked_")]
X_train[dummy_cols]=X_train[dummy_cols].astype(int)

age_median=X_train["Age"].median()
fare_median=X_train["Fare"].median()

#欠損補完
#X_trainのみ数値化
X_train["Age"]=X_train["Age"].fillna(age_median)
X_train["Pclass"]=pd.to_numeric(X_train["Pclass"],errors="coerce")
X_train["Fare"]=X_train["Fare"].fillna(fare_median)

#NaNを埋める
X_train=X_train.fillna(0)

#Sexの数値化
X_train["Sex"]=X_train["Sex"].map({"male":0,"female":1})

#家族人数（FamilySize）を作る
X_train["FamilySize"]=X_train["SibSp"]+X_train["Parch"]+1

#X_testの調整。train で決めたルールをそのまま適用
#testにも同じone-hot化
X_test=pd.get_dummies(X_test,columns=["Embarked"])
#列をtrainに合わせる
X_test=X_test.reindex(columns=X_train.columns,fill_value=0)

#ダミーを0/1のintにする
dummy_cols=[c for c in X_test.columns if c.startswith("Embarked_")]
X_test[dummy_cols]=X_test[dummy_cols].astype(int)

#欠損補完
#X_testのみ数値化
X_test["Age"]=X_test["Age"].fillna(age_median)
X_test["Pclass"]=pd.to_numeric(X_test["Pclass"],errors="coerce")
X_test["Fare"]=X_test["Fare"].fillna(fare_median)

#NaNを埋める
X_test=X_test.fillna(0)

#Sexの数値化
X_test["Sex"]=X_test["Sex"].map({"male":0,"female":1})

#家族人数（FamilySize）を作る
X_test["FamilySize"]=X_test["SibSp"]+X_test["Parch"]+1

#y_trainの欠損補完
y_train=pd.to_numeric(y_train,errors="coerce")

#NaNを埋める
y_train=y_train.fillna(0)

#ロジスティック回帰モデルの計算
model = LogisticRegression(max_iter=500)
model.fit(X_train, y_train)

#確率を取得。predict()は0or1、predict_proba()は確率
#[:,1] の意味は1 は 生存クラス。「生存する確率」だけを取り出している
y_prob=model.predict_proba(X_test)[:,1]

#ROC曲線の計算。しきい値を 1.0 → 0.0 まで動かしながら
#FPR（偽陽性率）、TPR（真陽性率）を計算している
fpr,tpr,thresholds=roc_curve(y_test,y_prob)

#AUCの計算
auc=roc_auc_score(y_test,y_prob)
print("AUC:",auc)

#プロット
#ROC曲線。判定のしきい値（threshold）を 0〜1 まで動かしたときの
#「誤検出」と「正しく当てた割合」の関係
plt.plot(fpr,tpr,label=f"AUC={auc:.3f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.legend()
plt.show()

#python train.py
