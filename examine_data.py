import pandas as pd

df = pd.read_excel('data/throughput_1week_september.xlsx')
print('Shape:', df.shape)
print('\nFirst 15 rows:')
print(df.head(15))
print('\n\nAll columns:')
for i, col in enumerate(df.columns):
    print(f'{i}: {col}')
print('\n\nRows 10-20:')
print(df.iloc[10:20])
