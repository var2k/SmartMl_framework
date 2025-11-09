# tests/test_trainer.py
import pandas as pd
from smartml import AutoTrainer

def test_fit_smoke():
    df = pd.DataFrame({
        "feat1":[1,2,3,4,5,6],
        "feat2":["a","b","a","b","a","b"],
        "target":[0,1,0,1,0,1]
    })
    trainer = AutoTrainer()
    trainer.fit(df, target="target")
    assert trainer.best_model is not None
    assert "models" in trainer.results
