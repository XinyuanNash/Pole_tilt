"""CPU-only checks; does not import the model or require private datasets."""
import tempfile,unittest
from pathlib import Path
import numpy as np
import app
class Tests(unittest.TestCase):
    def test_prompt_lines(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'prompts.txt';p.write_text('\ufeff# comment\ncar\ncar\n\nelectrical wire\n',encoding='utf-8')
            self.assertEqual(app.words(p),['car','electrical wire'])
    def test_discovery(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'a').mkdir();(p/'a/x.jpg').touch();(p/'y.PNG').touch()
            self.assertEqual(len(app.discover(p,True)),2)
            self.assertEqual(len(app.discover(p,False)),1)
    def test_prune_recomposes(self):
        broad=np.ones((10,10),bool);tiny=np.zeros_like(broad);tiny[0,0]=True
        cs=[dict(mask=broad,score=.7,area=100,fraction=1),dict(mask=tiny,score=.9,area=1,fraction=.01)]
        kept,ids=app.compose(cs,10,10,2)
        self.assertEqual(len(kept),1);self.assertTrue(np.all(ids==1))
    def test_duplicates(self):
        mask=np.ones((4,4),bool)
        cs=[dict(mask=mask,score=s,area=16,fraction=1) for s in [.5,.8]]
        self.assertEqual(len(app.dedup(cs)),1);self.assertEqual(app.dedup(cs)[0]['score'],.8)
    def test_no_detections(self):
        kept,ids=app.compose([],5,7,1);self.assertEqual(len(kept),0);self.assertEqual(int(ids.sum()),0)
if __name__=='__main__':unittest.main()
