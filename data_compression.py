import pandas as pd

chunks = pd.read_csv("PS_20174392719_1491204439457_log.csv", chunksize=100000)

df = pd.concat([chunk for chunk in chunks]).sample(n=50000)

df.to_csv("data_50k.csv", index=False)

print("Saved 50k rows from large dataset")