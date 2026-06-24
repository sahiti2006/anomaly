import pyarrow.parquet as pq
import pandas as pd

table = pq.read_table("UNSW_NB15_testing-set.parquet")

df = table.to_pandas()

df.to_csv("UNSW_NB15_testing-set.csv", index=False)