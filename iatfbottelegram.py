import telebot
import time
#from telegram.ext import *
#import Responses as R
TOKEN = "1630666394:AAGcLQNR32K3b4OsZRNOmdPXAwiz20BB64M"
bot = telebot.TeleBot(TOKEN)

import os
import pandas as pd
from ast import literal_eval

from cdqa.utils.converters import pdf_converter
from cdqa.pipeline import QAPipeline
from cdqa.utils.download import download_model

download_model(model='bert-squad_1.1', dir='./models')
!mkdir docs
  #FCA CSRs
  #FCA reqs for PPAP
  #Ford CSRs
  #Ford reqs for PPAP
  #GM CSRs

#!wget -P ./docs/ https://www.iatfglobaloversight.org/wp/wp-content/uploads/2020/08/FCA-US-LLC-CSR-IATF-16949-20200805-final.pdf
#!wget -P ./docs/ https://www.iatfglobaloversight.org/wp/wp-content/uploads/2016/12/FCA-US-LLC-CSR-PPAP-20161017.pdf
#!wget -P ./docs/ https://www.iatfglobaloversight.org/wp/wp-content/uploads/2021/01/Ford-IATF-CSR-for-IATF-16949-08Jan2021.pdf
#!wget -P ./docs/ https://www.iatfglobaloversight.org/wp/wp-content/uploads/2020/11/Ford_Specifics_for_PPAP-1Nov2020.pdf
#!wget -P ./docs/ https://www.iatfglobaloversight.org/wp/wp-content/uploads/2020/12/IATF-16949-GM-CSR-Dec-2020.pdf
df = pdf_converter(directory_path='./docs/')
#df.head()
pd.set_option('display.max_colwidth', -1)

cdqa_pipeline = QAPipeline(reader='./models/bert_qa.joblib', max_df=1.0)

#copy iatf.pdf on /docs before this
cdqa_pipeline.fit_retriever(df=df) #This fails if no pdf is uploaded

import joblib
import numpy as np

joblib.dump(cdqa_pipeline, './models/bert_qa_custom.joblib')
cdqa_pipeline=joblib.load('./models/bert_qa_custom.joblib')

@bot.message_handler(commands=['start', 'help'])
def start(message):
  bot.send_message(message.chat.id, "Hello I am IATF guru, a bot to answer your questions related to IATF, just type a single question")

@bot.message_handler(func=lambda message: True)
def echo_all(message):
  user_msg = str(message.text).lower()

  #query = 'What are the validation requirements'
  query = user_msg
  prediction = cdqa_pipeline.predict(query,2)
  pred=np.array(prediction)
  n1answer = 'Main answer: {}'.format(pred[0,0]) + "\n" + 'reference: {}'.format(pred[0,1]) + "\n"'paragraph: {}'.format(pred[0,2])
  n2answer = 'Secondary answer: {}'.format(pred[1,0]) + "\n" + 'reference: {}'.format(pred[1,1]) + "\n" + 'paragraph: {}'.format(pred[1,2])
#  n3answer = 'Third answer: {}'.format(pred[2,0]) + "\n" + 'reference: {}'.format(pred[2,1]) + "\n" + 'paragraph: {}'.format(pred[2,2])

#  mainanswer = 'question: {}'.format(query) + "\n" + "\n" + n1answer + "\n" + "\n" + n2answer #+ "\n" + "\n" + n3answer
  mainanswer = n1answer + "\n" + "\n" + n2answer
  bot.reply_to(message, mainanswer)

while True:
  try:
    bot.polling()
  except:
    time.sleep(5)
