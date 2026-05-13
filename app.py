import os
from flask import Flask, render_template, request
from infer import infer

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None

    if request.method == "POST":
        file = request.files.get("audio")

        if file:
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)

            output = infer(path)
            if output["mode"] == "classification":
                result = f"Prediction: {output['label']} (confidence: {output['score']:.4f})"
            else:
                result = (
                    f"Embedding score: {output['score']:.4f} "
                    "(current model has no classifier head)"
                )

    return render_template("index.html", result=result)

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(debug=True, port=port)