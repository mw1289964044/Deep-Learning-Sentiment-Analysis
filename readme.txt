#datachange函数的功能是将数据格式从json转换为csv并存储

#SA_dataprocess函数的功能是预处理csv格式的数据，也可以读取json形式的数据

#SVM_Model是TF-IDF和支持向量机模型串联预测

#Bayes_model_train是词袋模型和贝叶斯模型串联预测

#test函数是使用训练好的模型对测试集进行预测，并判断模型的准确率等指标

附带模型：
# KNN Classifier K近邻算法
Knn = KNeighborsClassifier()

# Logistic Regression Classifier 逻辑回归
Lr = LogisticRegression()

# Random Forest Classifier 随机森林
Rf = RandomForestClassifier()

# SVM Classifier 支持向量机
Svm = SGDClassifier()

# Naive Bayes 朴素贝叶斯
Nb = MultinomialNB()