from flask import Flask, request, render_template, send_file
import pandas as pd
import pickle
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = "uploads"

# تحميل الموديل والـ vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict_excel():
    if 'file' not in request.files:
        return "No file part"
    file = request.files['file']
    if file.filename == '':
        return "No selected file"
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    # قراءة الملف سواء CSV أو Excel
    if filename.endswith('.csv'):
        df = pd.read_csv(filepath)
    else:
        df = pd.read_excel(filepath)
    
    # التأكد إن العمود 'Resume' موجود
    if 'Resume' not in df.columns:
        return "No 'Resume' column found in file"
    
    texts = df['Resume'].astype(str).tolist()
    
    # تحويل النصوص بنفس الـ vectorizer القديم
    X = vectorizer.transform(texts)
    
    # التنبؤ
    df['Predicted Category'] = model.predict(X)
    
    # حفظ النتيجة بنفس نوع الملف الأصلي
    if filename.endswith('.csv'):
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], "predicted_" + filename)
        df.to_csv(output_path, index=False)
    else:
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], "predicted_" + filename)
        df.to_excel(output_path, index=False)
    
    return send_file(output_path, as_attachment=True)

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=True)




