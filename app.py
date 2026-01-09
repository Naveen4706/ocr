from flask import Flask, render_template, request
import cv2
import os
from ocr_tamil.ocr import OCR  

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


ocr = OCR(detect=True, lang=["tamil", "english"])

@app.route('/', methods=['GET', 'POST'])
def index():
    extracted_text = ""
    if request.method == 'POST':
        file = request.files['image']
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            
           
            img = cv2.imread(filepath)
            
           
            results = ocr.predict(img)
            
           
            if results:
                
                if isinstance(results[0], list):
                    flattened = [item for sublist in results for item in sublist]
                else:
                    flattened = results
                extracted_text = "\n".join(flattened)
            else:
                extracted_text = "No text detected in the image."

    return render_template('index.html', text=extracted_text)

if __name__ == '__main__':
    app.run(debug=True)