import os
import tempfile
import unittest
from flask import Flask
from paper_api import paper_api


class PaperApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["FAYAZ_PAPER_DB_PATH"] = os.path.join(self.tmp.name, "api.db")
        os.environ["FAYAZ_PAPER_TOKEN"] = "test-paper-token"
        app = Flask(__name__)
        app.register_blueprint(paper_api)
        self.client = app.test_client()
        self.headers = {"X-FAYAZ-PAPER-TOKEN": "test-paper-token"}

    def tearDown(self):
        os.environ.pop("FAYAZ_PAPER_DB_PATH", None)
        os.environ.pop("FAYAZ_PAPER_TOKEN", None)
        self.tmp.cleanup()

    def test_requires_token(self):
        response = self.client.get("/api/paper/status")
        self.assertEqual(response.status_code, 403)

    def test_status_reports_paper_only(self):
        response = self.client.get("/api/paper/status", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["mode"], "PAPER")
        self.assertFalse(data["orders_enabled"])
        self.assertFalse(data["broker_connected"])

    def test_create_and_list_paper_trade(self):
        payload = {"client_order_id": "api-1", "symbol": "NSE:NIFTY26DEC25000CE",
                   "option_type": "CE", "quantity": 10, "entry_price": "10",
                   "stop_price": "9", "target_price": "12"}
        response = self.client.post("/api/paper/trades", json=payload, headers=self.headers)
        self.assertEqual(response.status_code, 201)
        self.assertFalse(response.get_json()["orders_enabled"])
        listed = self.client.get("/api/paper/trades", headers=self.headers).get_json()
        self.assertEqual(len(listed["trades"]), 1)

    def test_rejects_invalid_trade(self):
        payload = {"client_order_id": "bad-1", "symbol": "NSE:NIFTY26DEC25000PE",
                   "option_type": "CE", "quantity": 10, "entry_price": "10",
                   "stop_price": "9", "target_price": "12"}
        response = self.client.post("/api/paper/trades", json=payload, headers=self.headers)
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
