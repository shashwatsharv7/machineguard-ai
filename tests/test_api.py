import sys
from pathlib import Path
import unittest
from pydantic import ValidationError
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.main import MachineInput, predict_failure, bundle

class InputTests(unittest.TestCase):
    def setUp(self):
        self.payload = dict(type='L', air_temperature=298., process_temperature=308., rotational_speed=1500., torque=40., tool_wear=10.)

    def test_invalid_measurements(self):
        for field, value in [('type', 'unknown'), ('torque', -1), ('air_temperature', float('nan')), ('tool_wear', float('inf'))]:
            with self.subTest(field=field), self.assertRaises(ValidationError):
                MachineInput(**(self.payload | {field: value}))

    def test_extra_fields_rejected(self):
        with self.assertRaises(ValidationError):
            MachineInput(**(self.payload | {'Machine failure': 1}))

    @unittest.skipIf(bundle is None, 'Train benchmark bundle to exercise inference')
    def test_prediction_contract(self):
        result = predict_failure(MachineInput(**self.payload))
        self.assertTrue(0 <= result['failure_probability'] <= 1)
        self.assertIn(result['predicted_failure'], (0, 1))
        self.assertEqual(result['threshold'], bundle['threshold'])
