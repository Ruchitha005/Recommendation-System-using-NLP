from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/results.html")
def results_page():
    return render_template("results.html")

@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.json
    keyword = data.get("keyword")

    from source import recommend_movies
    results = recommend_movies(keyword)
    return jsonify(results)

if __name__ == "__main__":
    app.run(debug=True)
