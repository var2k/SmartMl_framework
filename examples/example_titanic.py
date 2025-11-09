import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from smartml import AutoTrainer

df = pd.read_csv("data/titanic.csv")
trainer = AutoTrainer()
trainer.fit(df, target="Survived")
print(trainer.results)
print(trainer.evaluate())
trainer.export_model("titanic_best.pkl")
