import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import main

class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self.payload = dict(type='L', air_temperature=298, process_temperature=308, rotational_speed=1500, torque=40, tool_wear=10)

    def test_health(self):
        self.assertEqual(self.client.get('/').status_code, 200)

    def test_invalid_input(self):
        for payload in [{}, self.payload | {'type': 'X'}, self.payload | {'torque': -1}, self.payload | {'unexpected': 1}]:
            self.assertEqual(self.client.post('/predict', json=payload).status_code, 422)

    def test_unavailable_model(self):
        with patch.object(main, 'bundle', None):
            self.assertEqual(self.client.post('/predict', json=self.payload).status_code, 503)

    @unittest.skipIf(main.bundle is None, 'Requires generated bundle')
    def test_real_prediction(self):
        response = self.client.post('/predict', json=self.payload)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result['threshold'], main.bundle['threshold'])
        self.assertTrue(0 <= result['failure_probability'] <= 1)
