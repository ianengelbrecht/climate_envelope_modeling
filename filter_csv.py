# just for general filtering

import pandas as pd

df = pd.read_csv("./trim_alb/observations-655798.csv")

# Keep only records north of the equator
df_north = df[df["latitude"] > 0]

df_north.to_csv("./trim_alb_north/trim_alb_north.csv", index=False)