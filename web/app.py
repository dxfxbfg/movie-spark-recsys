import json
import os

from flask import Flask, render_template, request

BASE = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.environ.get("MOVIE_RESULTS", os.path.join(os.path.dirname(BASE), "results"))

app = Flask(__name__)

AGE_LABEL = {1: "18 岁以下", 18: "18-24", 25: "25-34", 35: "35-44", 45: "45-49", 50: "50-55", 56: "56 以上"}


def load(name):
    path = os.path.join(RESULT_DIR, name)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@app.route("/")
def index():
    stats = load("stats.json")
    kpi = stats.get("kpi", {})
    return render_template("index.html", page="index", stats=stats, kpi=kpi)


@app.route("/rank")
def rank():
    stats = load("stats.json")
    return render_template("rank.html", page="rank", stats=stats)


@app.route("/rec")
def rec():
    data = load("recommend.json")
    cases = data.get("cases", [])
    uid = request.args.get("user", type=int)
    case = next((c for c in cases if c["user"] == uid), cases[0] if cases else None)
    return render_template("rec.html", page="rec", data=data, cases=cases, case=case)


@app.template_filter("compact")
def compact(value):
    return "{:,}".format(int(value))


@app.template_filter("age")
def age(value):
    return AGE_LABEL.get(int(value), str(value))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
