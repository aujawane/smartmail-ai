import unittest
import tempfile
from pathlib import Path
from src.models.naive_bayes import train_model, load_model

class BaselineTest(unittest.TestCase):
    def test_prediction_and_reload(self):
        model = train_model(['meeting schedule tomorrow','project meeting notes','free prize claim now','claim cash free prize'],[0,0,1,1])
        samples = ['free prize claim','project meeting schedule']
        probs = model.predict_spam_probability(samples)
        self.assertGreater(probs[0], .5)
        self.assertLess(probs[1], .5)
        self.assertTrue(all(0 <= p <= 1 for p in probs))
        self.assertEqual(model.predict_spam_probability([]), [])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'model.joblib'
            model.save(path)
            self.assertEqual(probs, load_model(path).predict_spam_probability(samples))

if __name__ == '__main__':
    unittest.main()
