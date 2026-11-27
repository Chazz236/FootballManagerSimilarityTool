import pandas as pd

attr_cols = [
    'Acc', 'Aer', 'Agg', 'Agi', 'Ant', 'Bal', 'Bra', 'Cmd', 'Cmp', 'Cnt',
    'Com', 'Cor', 'Cro', 'Dec', 'Det', 'Dri', 'Ecc', 'Fin', 'Fir', 'Fla',
    'Fre', 'Han', 'Hea', 'Jum', 'Kic', 'L Th', 'Ldr', 'Lon', 'Mar', 'Nat',
    'OtB', '1v1', 'Pac', 'Pas', 'Pen', 'Pos', 'Pun', 'Ref', 'Sta', 'Str',
    'Tck', 'Tea', 'Tec', 'Thr', 'TRO', 'Vis', 'Wor'
]


def value_cleaner(value):
    if pd.isna(value) or value == '-':
        return 0

    cleaned = str(value).replace('£', '').replace(',', '').strip()

    if 'M' in cleaned:
        return int(float(cleaned.replace('M', '')) * 1_000_000)
    if 'K' in cleaned:
        return int(float(cleaned.replace('K', '')) * 1_000)

    return int(float(cleaned))


def wage_cleaner(wage):
    if pd.isna(wage) or wage == '-':
        return 0

    cleaned = (
        str(wage)
        .replace('£', '')
        .replace(' p/w', '')
        .replace(',', '')
        .strip()
    )

    return int(float(cleaned))


def clean_and_process(html_path, output_csv):
    df = pd.read_html(html_path, flavor='html5lib')[0]

    if 'Inf' in df.columns:
        df = df.drop(columns=['Inf'])

    df = df.replace('', '-')
    df['Name'] = df['Name'].astype(str).str.split(' - ').str[0]
    df['Age'] = df['Age'].astype(int)
    df['Height'] = df['Height'].astype(str).str.replace(' cm', '', regex=False).astype(int)
    df['Weight'] = df['Weight'].astype(str).str.replace(' kg', '', regex=False).astype(int)
    df['Value'] = df['Value'].apply(value_cleaner)
    df['Wage'] = df['Wage'].apply(wage_cleaner)
    df['Club'] = df['Club'].fillna('-')
    df[attr_cols] = df[attr_cols].astype(int)

    df.to_csv(output_csv, index=False, encoding='utf-8')
    return df


if __name__ == '__main__':
    clean_and_process('fm2020_players_june_2019.html', 'fm2020_players_june_2019.csv')
