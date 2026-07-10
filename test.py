import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn import metrics
df = pd.read_csv('D:\code\\6407project1\\dataset\\train.csv', encoding='ISO-8859-1',
	                   header=None, names=['reviews', 'sentiments'])
x=df['reviews'] #自变量
y=df['sentiments']  #因变量
Bayes=joblib.load('D:\\code\\6407project1\\SVM.pkl') #加载模型
y_pred = Bayes.predict(x) #预测结果和pipe一致
df['pred02']=y_pred #将预测结果保存到dataframe中
print(metrics.classification_report(y, y_pred))