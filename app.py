from flask import Flask, render_template, request
import os

from model import predict
from explain import explain_image
from suggestions import generate_suggestion

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads/"

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict_route():
    file = request.files['image']

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    label = predict(filepath)
    explanation = explain_image(filepath)
    suggestion = generate_suggestion(label)

    return render_template("index.html",
                           prediction=label,
                           image=filepath,
                           explanation=explanation,
                           suggestion=suggestion)

if __name__ == "__main__":
    app.run(debug=True)