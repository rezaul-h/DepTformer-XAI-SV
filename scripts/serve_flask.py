# scripts/serve_flask.py
from __future__ import annotations
import os
from depressor.serving.flask_app.app import app

if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    debug = bool(int(os.environ.get("DEBUG", "0")))
    app.run(host=host, port=port, debug=debug)
