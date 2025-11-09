import pandas as pd
from smartml import AutoTrainer

# Load a sample dataset
df = pd.read_csv("data/titanic.csv")  # make sure the CSV file exists

# Initialize and train
trainer = AutoTrainer()
trainer.fit(df, target="Survived")

# Check results
print(trainer.results)
print(trainer.evaluate())

# Export the trained model
trainer.export_model("titanic_best.pkl")
