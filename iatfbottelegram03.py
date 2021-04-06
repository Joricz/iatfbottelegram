!pip install torch==1.2.0 -f https://download.pytorch.org/whl/cu100/torch_stable.html
import telebot
import time
import os
import pandas as pd
import joblib
import numpy as np

from ast import literal_eval
from cdqa.utils.converters import pdf_converter
from cdqa.pipeline import QAPipeline
from cdqa.utils.download import download_model

TOKEN = "1630666394:AAGcLQNR32K3b4OsZRNOmdPXAwiz20BB64M"
bot = telebot.TeleBot(TOKEN)

#download_model(model='bert-squad_1.1', dir='./models')
#!mkdir docs

#df = pdf_converter(directory_path='./docs/')
#df = pdf_converter(directory_path='./')
#pd.set_option('display.max_colwidth', -1)

#cdqa_pipeline = QAPipeline(reader='./models/bert_qa.joblib', max_df=1.0)

#copy iatf.pdf on /docs before this
#cdqa_pipeline.fit_retriever(df=df) #This fails if no pdf is uploaded


#joblib.dump(cdqa_pipeline, './models/bert_qa_custom.joblib')
#cdqa_pipeline=joblib.load('./models/bert_qa_custom.joblib')
#cdqa_pipeline=joblib.load('./bert_qa_custom.joblib')
#joblib.dump(cdqa_pipeline, 'https://drive.google.com/file/d/1H3yhxnzCg1n-lVD0AxTQPMwszkJfyxHw/')
bert_qa_custom="https://drive.google.com/file/d/1H3yhxnzCg1n-lVD0AxTQPMwszkJfyxHw/view?usp=sharing"
cdqa_pipeline=joblib.load('./bert_qa_custom.joblib')
#https://drive.google.com/file/d/1H3yhxnzCg1n-lVD0AxTQPMwszkJfyxHw/view?usp=sharing
#https://drive.google.com/file/d/1H3yhxnzCg1n-lVD0AxTQPMwszkJfyxHw/
#https://drive.google.com/file/d/1H3yhxnzCg1n-lVD0AxTQPMwszkJfyxHw/view?usp=sharing

@bot.message_handler(commands=['start', 'help'])
def start(message):
  bot.send_message(message.chat.id, "Hello I am IATF guru, a bot to answer your questions related to IATF, just type a single question")

@bot.message_handler(func=lambda message: True)
def echo_all(message):
  user_msg = str(message.text).lower()

  query = user_msg
  prediction = cdqa_pipeline.predict(query,2)
  pred=np.array(prediction)
  n1answer = 'Main answer: {}'.format(pred[0,0]) + "\n" + 'reference: {}'.format(pred[0,1]) + "\n"'paragraph: {}'.format(pred[0,2])
  n2answer = 'Secondary answer: {}'.format(pred[1,0]) + "\n" + 'reference: {}'.format(pred[1,1]) + "\n" + 'paragraph: {}'.format(pred[1,2])
  mainanswer = n1answer + "\n" + "\n" + n2answer
  bot.reply_to(message, mainanswer)

while True:
  try:
    bot.polling()
  except:
    time.sleep(5)
