import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from flask import Flask, render_template, request, redirect, url_for
from keras.models import load_model
import numpy as np
from keras.preprocessing import image
import requests
from datetime import datetime

app = Flask(__name__)
model_path = 'model/lumpy_model.h5'

lumpy_model_evaluated=False
lumpy_model_result=""
model_lumpy=load_model(model_path)

@app.route('/',methods=["GET"])
def home():
    global lumpy_model_evaluated
    lumpy_model_evaluated = False
    return render_template('home.html')

@app.route("/lumpy_detector",methods=['POST','GET'])
def lumpy_detector():
    global lumpy_model_evaluated,lumpy_model_result
    return render_template('lumpy_detector.html',model_result=lumpy_model_result,
        model_evaluated=lumpy_model_evaluated)

@app.route("/prediction_lumpy",methods=['POST','GET'])
def prediction_lumpy():
    img=request.files('img');
    img.save('./static/images/img.png')
    input_image= image.load_img('./static/images/img.png', target_size = (200, 200))
    input_image = image.img_to_array(input_image)
    input_image = np.expand_dims(input_image, axis = 0)
    result = model_lumpy.predict(input_image)
    global lumpy_model_result
    if result[0][0] == 1:
        lumpy_model_result = 'Healthy'
    else:
        lumpy_model_result = 'Lumpy'
    global lumpy_model_evaluated
    lumpy_model_evaluated = True
    return redirect(url_for('lumpy_detector'))

if __name__=='__main__':
    app.run(debug=True)

