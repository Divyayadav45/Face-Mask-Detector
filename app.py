from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
import numpy as np
import base64
import io
from tensorflow.keras.models import load_model
from PIL import Image
from flask_sqlalchemy import SQLAlchemy
import os
from werkzeug.utils import secure_filename
from datetime import datetime

# ---------------- Initialization ----------------
app = Flask(__name__)
app.secret_key = 'divya12345secret'

# Load trained model
model = load_model('mymodel.h5')

# Configure database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# ---------------- Models ----------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)
    images = db.relationship('ImageRecord', backref='user', lazy=True)


class ImageRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(200), nullable=False)
    result = db.Column(db.String(50))
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)

# ---------------- Configuration ----------------
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ---------------- Routes ----------------

@app.route('/')
def home():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_id = session['user_id']
    user = User.query.get(user_id)
    images = ImageRecord.query.filter_by(user_id=user_id).order_by(ImageRecord.uploaded_at.desc()).all()
    return render_template('dashboard.html', user=user, images=images)



@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        user = User.query.filter_by(email=email, password=password).first()

        if user:
            session['user_id'] = user.id
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid email or password', 'danger')
            return redirect(url_for('login'))
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.pop('user_id', None)
    flash('Logged out successfully!', 'info')
    return redirect(url_for('login'))


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']

        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash("User already exists! Please login.", "warning")
            return redirect(url_for('login'))

        new_user = User(name=name, email=email, password=password)
        db.session.add(new_user)
        db.session.commit()
        flash("Signup successful! Please login.", "success")
        return redirect(url_for('login'))

    return render_template('signup.html')


# ---------------- Prediction (File Upload) ----------------
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        flash("No file uploaded", "danger")
        return redirect(url_for('home'))

    img_file = request.files['file']
    if img_file.filename == '':
        flash("No selected file", "warning")
        return redirect(url_for('home'))

    # Secure and unique filename
    filename = secure_filename(img_file.filename)
    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S_')}{filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    img_file.save(filepath)

    # Prepare image for prediction
    img = Image.open(filepath).resize((150, 150))
    img = np.expand_dims(np.array(img) / 255.0, axis=0)
    prediction = model.predict(img)[0][0]
    label = 'No Mask 😷' if prediction > 0.5 else 'Mask 😊'

    # Save record in DB
    if 'user_id' in session:
        new_record = ImageRecord(filename=filename, result=label, user_id=session['user_id'])
        db.session.add(new_record)
        db.session.commit()

    flash(f"Prediction: {label}", "info")
    return render_template('index.html', result=label, image_path=filepath)


# ---------------- Prediction (Camera) ----------------
@app.route('/predict_camera', methods=['POST'])
def predict_camera():
    if 'user_id' not in session:
        return jsonify({'result': 'Please login first'})

    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'result': 'No image received'})

    try:
        img_data = data['image'].split(",")[1]
        image_bytes = base64.b64decode(img_data)
    except Exception as e:
        return jsonify({'result': 'Invalid image data'})

    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_camera.jpg"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    # Save camera image
    with open(filepath, "wb") as f:
        f.write(image_bytes)

    img = Image.open(io.BytesIO(image_bytes)).resize((150, 150))
    img = np.expand_dims(np.array(img) / 255.0, axis=0)
    prediction = model.predict(img)[0][0]
    label = 'No Mask 😷' if prediction > 0.5 else 'Mask 😊'

    # Save record in DB
    new_record = ImageRecord(filename=filename, result=label, user_id=session['user_id'])
    db.session.add(new_record)
    db.session.commit()

    return jsonify({'result': label})


# ---------------- History Page ----------------
@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_id = session['user_id']
    user = User.query.get(user_id)
    images = ImageRecord.query.filter_by(user_id=user_id).order_by(ImageRecord.uploaded_at.desc()).all()
    return render_template('history.html', user=user, images=images)


# ---------------- Main ----------------
if __name__ == '__main__':
    # 🔥 Always rebuild the database if schema changes
    if not os.path.exists('users.db'):
        with app.app_context():
            db.create_all()
    app.run(debug=True)
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)