# استخدم نسخة بايثون خفيفة
FROM python:3.11-slim

# مجلد العمل داخل الحاوية
WORKDIR /app

# نسخ ملف المتطلبات وتثبيت المكتبات
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# نسخ باقي المشروع (app.py، model، templates، uploads)
COPY . .

# فتح البورت 5000
EXPOSE 5000

# أمر التشغيل لتشغيل Flask
CMD ["python", "app.py"]
