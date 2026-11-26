
import pandas as pd

file_path = "data/raw/wustl_iiot_2021.csv"

df = pd.read_csv(file_path, nrows=10)

columns = [
    "StartTime",
    "LastTime",
    "Dur",
    "TcpRtt",
    "IdleTime",
    "Sum",
    "pLoss"
]

print(df[columns].to_string(index=False))

