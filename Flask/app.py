from flask import Flask,render_template,request
from pickle import load
import pandas as pd
import xgboost as xgb
import warnings

# Suppress warnings about version mismatch
warnings.filterwarnings('ignore', category=UserWarning)

app = Flask(__name__)

# Load the original pickled model
with open('CKD.pkl', 'rb') as file:
    model = load(file)

# Load the label encoder
with open('Label_Encoder.pkl', 'rb') as file:
    label_enc = load(file)

Categorical = ['rbc','rc','pc','ba','bgr','htn','dm','cad','appet','pe','ane','pcc']
@app.route('/')
def home_page():
    return render_template('landing.html')
@app.route('/ckd_predict')
def start_page():
    return render_template('index.html')
@app.route('/predict',methods=['POST','GET'])
def predict():
    if request.method == 'POST':
        age=float(request.form['Age'])
        # Extract systolic blood pressure (first number before /)
        bp_value = request.form['bp']
        bp = float(bp_value.split('/')[0]) if '/' in bp_value else float(bp_value)
        sg=float(request.form['sg'])
        bu=float(request.form['bu'])
        sc=float(request.form['sc'])
        sod=float(request.form['sod'])
        pot=float(request.form['pot'])
        hemo=float(request.form['hemo'])
        wc=float(request.form['wc'])
        rc=request.form['rc']
        al=float(request.form['al'])
        su=float(request.form['su'])
        rbc=request.form['rbc']
        pc=request.form['pc']
        pcc=request.form['pcc']
        ba=request.form['ba']
        bgr=float(request.form['bgr'])
        dm=request.form['htn']
        cad=request.form['cad']
        appet=request.form['appet']
        htn=request.form['htn']
        pe=request.form['pe']
        ane=request.form['ane']
        column = [[age,bp,sg,al,su,rbc,pc,pcc,ba,bgr,bu,sc,sod,pot,hemo,wc,rc,htn,dm,cad,appet,pe,ane]]
        data = pd.DataFrame(column,columns = ['age','bp','sg','al','su','rbc','pc','pcc','ba','bgr','bu','sc','sod','pot','hemo','wc','rc','htn','dm','cad','appet','pe','ane'])
        for i in Categorical:
            data[i]=label_enc.fit_transform(data[i])
        prediction = model.predict(data)[0]
        if prediction == [1]:
            return render_template('NoCKD.html')
        elif prediction ==[0]:
            return render_template('CKD.html')
        else:
            return f'An error occured'
    else:
        f'Request Method Error'
@app.route('/CKD')
def CKD():
    return render_template('CKD.html')

@app.route('/NoCKD')
def NoCKD():
    return render_template('NoCKD.html')

if __name__=='__main__':
    app.run(debug=True)