"""WSGI application factory using the same input contract as the ASGI example."""

from flask import Flask, jsonify, request
from pydantic import ValidationError

from .schemas import TextRequest, count_text


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    @app.post("/predict")
    def predict():
        try:
            payload = TextRequest.model_validate(request.get_json())
        except ValidationError:
            return jsonify(error="invalid text request"), 422
        return jsonify(characters=count_text(payload.text), engine="deterministic-demo")

    return app
