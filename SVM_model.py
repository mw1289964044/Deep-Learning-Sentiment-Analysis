import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
import joblib
from sklearn import metrics

df = pd.read_csv("dataset/train01.csv", encoding='utf-8')
df = df.sample(frac=1.0).reset_index(drop=True)

x=df['reviews'] #自变量
y=df['sentiments']  #因变量

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=1) #划分测试集和训练集

# TF-IDF
tfidf_vectorizer = TfidfVectorizer(max_df=0.80, min_df=2)

# SVM 模型
Svm = SGDClassifier()

#使用pipe函数进行模型串联增加准确率
pipe = make_pipeline(tfidf_vectorizer, Svm)
pipe.fit(x_train, y_train)

# 预测测试集
y_pred = pipe.predict(x_test)

# 创建一个 DataFrame 来存储测试集和预测结果
test_results = pd.DataFrame({'reviews': x_test, 'actual_sentiments': y_test, 'predicted_sentiments': y_pred})

# 打印前几行的结果
print(test_results.head())

# 打印分类报告
print(metrics.classification_report(y_test, y_pred))

# 保存模型
joblib.dump(pipe, 'SVM.pkl')
