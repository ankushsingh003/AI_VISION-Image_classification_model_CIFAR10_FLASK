import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template, url_for
from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Configure upload folder
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(os.path.join(app.root_path, UPLOAD_FOLDER)):
    os.makedirs(os.path.join(app.root_path, UPLOAD_FOLDER))

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit

# CIFAR-10 Class Names
CLASS_NAMES = ['Airplane', 'Automobile', 'Bird', 'Cat', 'Deer', 
               'Dog', 'Frog', 'Horse', 'Ship', 'Truck']

# Load Model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, '..', 'model.h5')
# MODEL_PATH = 'model.h5' # Fallback for some environments
model = None

def load_trained_model():
    global model
    if model is None:
        try:
            if os.path.exists(MODEL_PATH):
                model = tf.keras.models.load_model(MODEL_PATH)
                print("Model loaded successfully.")
            else:
                print(f"Model not found at {MODEL_PATH}")
        except Exception as e:
            print(f"Error loading model: {e}")

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    image_url = None
    error = None

    # Try loading model on first request if not loaded
    if model is None:
        load_trained_model()

    if request.method == 'POST':
        if 'file' not in request.files:
            error = 'No file part'
            return render_template('index.html', error=error)
        
        file = request.files['file']
        
        if file.filename == '':
            error = 'No selected file'
            return render_template('index.html', error=error)

        if file:
            try:
                # Save file
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.root_path, app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)

                # Preprocess image
                img = Image.open(filepath)
                img = img.resize((32, 32))  # Resize to model input shape
                img_array = np.array(img)

                # Handle RGBA or Grayscale
                if img_array.shape[-1] == 4:
                     img_array = img_array[..., :3]  # Drop alpha
                if len(img_array.shape) == 2:
                     img_array = np.stack((img_array,)*3, axis=-1) # Grayscale to RGB

                # Normalize (0-1)
                img_array = img_array.astype('float32') / 255.0
                img_array = np.expand_dims(img_array, axis=0)  # Batch dimension

                # Predict
                if model:
                    predictions = model.predict(img_array)
                    class_idx = np.argmax(predictions[0])
                    prediction = CLASS_NAMES[class_idx]
                else:
                    error = "Model not loaded. Please save 'model.h5' in the project root."

                image_url = url_for('static', filename=f'uploads/{filename}')

            except Exception as e:
                error = f"Error processing image: {str(e)}"

    return render_template('index.html', prediction=prediction, image_url=image_url, error=error)

if __name__ == '__main__':
    load_trained_model()
    app.run(debug=True, port=5000)
