"""Legacy Flask compatibility for local health checks.

Use plug-play serve for the canonical API and Studio. No legacy provider path runs here.
"""

from flask import Flask, jsonify

from voice_agent import Studio


def create_app(studio: Studio | None = None):
    app = Flask(__name__)
    app.config.update(DEBUG=False, MAX_CONTENT_LENGTH=1024)

    @app.get("/api/test")
    def test():
        return jsonify(success=True, canonical="plug-play serve")

    @app.get("/api/status")
    def status():
        return jsonify(mode="legacy", completed=studio.metrics() if studio else {})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8766, debug=False)
