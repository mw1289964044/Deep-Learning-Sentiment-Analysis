#载入数据并转换为列表
import pandas as pd
import json
def get_data(flie_path):
    tweets = []
    file = open(flie_path, 'r')
    #分行读取
    for line in file.readlines():
        dic = json.loads(line)#将json转化为字典形式
        text = str(dic.get('text', '!'))#防止出现text为空的情况
        tweets.append(text)
    return tweets
#预处理数据
#去除网络链接符号
import re

def remove(text):
    text = re.sub(r'(https|http)?:\/\/(\w|\.|\/|\?|\=|\&|\%)*\b', '', text, flags=re.MULTILINE)
	
    return (text)

#处理数据，去除标点符号，分词
import enchant
from nltk.tokenize import TweetTokenizer

def get_word(text):

    USdict = enchant.Dict("en_US") #调用英语词典
    text = text.replace('.', ' ') #将句号替换为空格
    tknzr = TweetTokenizer(strip_handles=True, reduce_len=True) #删除句柄
    rawwords = tknzr.tokenize(text) #进行语句分词
    words = [word.lower() for word in rawwords if USdict.check(word) and word.isalpha() and len(word) > 2]  #判断是否是长度大于2的英文单词并转化为小写字母

    return words

#处理数据，进行词性还原，并且过滤掉停用词
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.corpus import wordnet

stoplist = set(stopwords.words('english'))#停用词词典
wnl = WordNetLemmatizer()  # 初始化词形还原器

def get_pos_word(words):
	#进行词性判断

    def get_wordnet_pos(tag):
        if tag.startswith('J'):
            return wordnet.ADJ
        elif tag.startswith('V'):
            return wordnet.VERB
        elif tag.startswith('N'):
            return wordnet.NOUN
        elif tag.startswith('R'):
            return wordnet.ADV
        else:
            return None

    words = pos_tag(words) #词性标注

    pos_word = [wnl.lemmatize(tag[0], pos=get_wordnet_pos(tag[1]) or wordnet.NOUN) for tag in words] #词形还原

    # 停用词过滤
    cleanwords = [word for word in pos_word if word not in stoplist]

    return cleanwords

if __name__ == '__main__':
    file = pd.read_csv('D:\code\\6407project1\\dataset\\train.csv', encoding='ISO-8859-1',
	                   header=None, names=['reviews', 'sentiments']) #pandas dataframe自定义列表名

    df = file
	#去除链接
    df['reviews'] = df['reviews'].apply(remove)
	
	# 分词
    df['reviews'] = df['reviews'].apply(get_word)
	
	# 文本处理结果
    df['reviews'] = df['reviews'].apply(get_pos_word)
	
	# 删除tweets中的空列表
    df = df[~(df['reviews'].str.len() == 0)]
	
	# 转换字符串
    df['reviews'] = df['reviews'].apply(lambda x: ' '.join(x))

    # 打乱顺序
    df = df.sample(frac=1.0).reset_index(drop=True)

    #保存文本
    df.to_csv("D:\code\\6407project1\\dataset\\train01.csv", encoding='utf-8',index=None)