def validate_data(df):
    if df.isnull().values.any():
        raise ValueError("Missing values detected")
    if len(df) < 252:
        raise ValueError("Not enough historical data")
    return True
