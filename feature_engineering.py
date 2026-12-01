def create_features(df, window=6):

    features = ['HR', 'O2Sat', 'Temp', 'SBP', 'MAP', 'DBP', 'Resp']

    for col in features:
        # 🔥 SHIFT to avoid future leakage
        df[f'{col}_mean'] = df[col].shift(1).rolling(window).mean()
        df[f'{col}_std']  = df[col].shift(1).rolling(window).std()
        df[f'{col}_min']  = df[col].shift(1).rolling(window).min()
        df[f'{col}_max']  = df[col].shift(1).rolling(window).max()

    df = df.dropna()
    return df