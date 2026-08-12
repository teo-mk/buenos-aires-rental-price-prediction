import pandas as pd
import numpy as np
import re

def min_max_normalization(df: pd.DataFrame, column: str, min_value: float, max_value: float) -> pd.DataFrame:
    """
    Normalizes a column in a dataframe using min-max normalization.
    --------------
    params:
    * df(DataFrame): DataFrame
    * column(string): Column to normalize
    * min_value(float): Min value to normalize
    * max_value(float): Max value to normalize
    --------------
    returns:
    * df(DataFrame): DataFrame with the normalized column
    """
    df=df.copy()
    df[column] = (df[column] - min_value) / (max_value - min_value)
    return df

def fix_Antiguedad_column(df: pd.DataFrame, max_val: float): 
    """
    Fix the Antiguedad column in the dataframe. Will take the numeric part of the string and convert it to a float.
    Then if its greater than max_val it will be converted to the current year - the value.
    If its nan it will be left as is.
    --------------
    params:
    * df(DataFrame): DataFrame
    * max_val(float): Max value to consider as a valid Antiguedad
    --------------
    returns:
    * df(DataFrame): DataFrame with the fixed Antiguedad column
    """
    column = 'Antiguedad'
    current_year = 2024
    for idx, ano_value in df[column].items():
        if pd.isna(ano_value):
            continue

        numeric_part = re.findall(r"[-+]?\d*\.\d+|\d+", str(ano_value))
        if numeric_part:
            ano_float = float(numeric_part[0])
            if ano_float > max_val and ano_float <= current_year:
                antiguedad = current_year - ano_float # It's a year, convert it to an antiguedad
                df.loc[idx, column] = antiguedad
            else:
                df.loc[idx, column] = ano_float # It's a valid antiguedad

    df[column] = pd.to_numeric(df[column], errors='coerce')

    return df

def handle_generic_column(df: pd.DataFrame, column: str, min_val: float, max_val: float, train: bool,
                        handle_range: str, handle_missing: str, info_df: dict):
    """
    Handle a generic column in the dataframe. Can handle range errors {Map, Median, Mean, Cut} and 
    missing errors {Cut, Median, Mean}. If train will save the info in the info_df, if not will use the info_df.
    --------------
    params:
    * df(DataFrame): DataFrame
    * column(string): Column to handle
    * min_val(float): Min value to consider as a valid value
    * max_val(float): Max value to consider as a valid value
    * train(bool): If its training or not
    * handle_range(string): How to handle range errors {Map, Median, Mean, Cut}
    * handle_missing(string): How to handle missing errors {Cut, Median, Mean}
    * info_df(DataFrame): DataFrame to save the info
    --------------
    returns:
    * df(DataFrame): DataFrame with the fixed column
    * info_df(DataFrame): DataFrame with the info of the column
    """
    if train:
        value_value_mask = df[column].between(min_val, max_val)
        valid_values_df = df.loc[value_value_mask, column]

        mean = int(valid_values_df.mean())
        median = valid_values_df.median()
        min_val = valid_values_df.min()
        max_val = valid_values_df.max()

        new_row  = {'Column': column, 'Min': min_val, 'Max': max_val, 'Mean': mean, 'Median': median}
        info_df.loc[len(info_df)] = new_row

    else:
        min_val = info_df[info_df['Column'] == column]['Min'].values[0]
        max_val = info_df[info_df['Column'] == column]['Max'].values[0]

    if handle_range == "Map" or handle_range == "Cut":
        range_value = handle_range
    else:
        range_value = info_df[info_df['Column'] == column][handle_range].values[0]

    if handle_missing == "Cut":
        missing_value = None
    else:
        missing_value = info_df[info_df['Column'] == column][handle_missing].values[0]

    df = map_range_errors(df, column, min_val, max_val, range_value)
    df = map_missing_errors(df, column, missing_value)
    df = min_max_normalization(df, column, min_val, max_val)

    return df, info_df

def handle_Antiguedad_column(df: pd.DataFrame, train: bool, handle_range: str, handle_missing: str, info_df: dict):
    """
    Handle the Antiguedad column in the dataframe. Will fix the column and then handle the range and missing errors.
    --------------
    params:
    * df(DataFrame): DataFrame
    * train(bool): If its training or not
    * handle_range(string): How to handle range errors {Map, Median, Mean, Cut}
    * handle_missing(string): How to handle missing errors {Cut, Median, Mean}
    * info_df(DataFrame): DataFrame to save the info
    --------------
    returns:
    * df(DataFrame): DataFrame with the fixed Antiguedad column
    * info_df(DataFrame): DataFrame with the info of the Antiguedad column
    """
    column = 'Antiguedad'
    min_val = 0
    max_val = 200
    df = fix_Antiguedad_column(df, max_val)

    df, info_df = handle_generic_column(df, column, min_val, max_val, train, handle_range, handle_missing, info_df)

    return df, info_df

def handle_categorical_cols(df: pd.DataFrame, train: bool, mean_encoding_df: pd.DataFrame):
    """
    Handle the categorical columns in the dataframe. Will create dummy variables for some columns and mean encode others.
    --------------
    params:
    * df(DataFrame): DataFrame
    * train(bool): If its training or not
    * mean_encoding_df(DataFrame): DataFrame to save the mean encoding info
    --------------
    returns:
    * df(DataFrame): DataFrame with the fixed categorical columns
    * mean_encoding_df(DataFrame): DataFrame with the mean encoding info
    """
    to_dummy = ['ITE_ADD_STATE_NAME', 'ITE_TIPO_PROD']
    for col in to_dummy:
        df = pd.get_dummies(df, columns=[col], prefix=col)

    #Mean encoding
    col = 'ITE_ADD_CITY_NAME'
    if train:
        uniques = df[col].unique().tolist()
        for unique in uniques:
            mean = df[df[col] == unique]['precio_pesos_constantes'].mean()
            mean_lat = float(df[df[col] == unique]['LATITUDE'].mean())
            mean_lon = float(df[df[col] == unique]['LONGITUDE'].mean())
            centroid = (mean_lat, mean_lon)
            new_row = {'Column': unique, 'Means': mean, 'Centroids': centroid}
            mean_encoding_df.loc[len(mean_encoding_df)] = new_row

    means = mean_encoding_df['Means']
    centroids = mean_encoding_df['Centroids']
    uniques = df[col].unique().tolist()
    encoded_cols = mean_encoding_df['Column'].tolist()

    for unique in uniques:
        if unique in encoded_cols:
            index = encoded_cols.index(unique)
            df.loc[df[col] == unique, col] = means.iloc[index]

        else: # If the city is not in the training set, we assign it to the closest city
            centroid_unique = (df[df[col] == unique]['LATITUDE'].mean(), df[df[col] == unique]['LONGITUDE'].mean())
            min_distance = np.inf
            closest_col = None
            for encoded_col in encoded_cols:
                index = encoded_cols.index(encoded_col)
                centroid = centroids.iloc[index]
                centroid = centroid[1:-1].split(',') # (lat, lon) -> [lat, lon]
                centroid = [float(x) for x in centroid]
                distance = (centroid[0] - centroid_unique[0])**2 + (centroid[1] - centroid_unique[1])**2
                if distance < min_distance:
                    min_distance = distance
                    closest_col = encoded_col

            index = encoded_cols.index(closest_col)
            df.loc[df[col] == unique, col] = means.iloc[index]

    df[col] = pd.to_numeric(df[col], errors='coerce')
    return df, mean_encoding_df

def handle_binary_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle the important binary columns in the dataframe. Will convert the columns to 0 and 1.
    If the column is nan it will be converted to 0, as it follows the same distribution. See estudio_features.ipynb
    --------------
    params:
    * df(DataFrame): DataFrame
    --------------
    returns:
    * df(DataFrame): DataFrame with the fixed binary columns
    """
    df = df.copy()
    binary_cols = ['Amoblado', 'AccesoInternet', 'Gimnasio', 'Laundry', 'Calefaccion',
                    'SalonDeUsosMul', 'AireAC', 'Jacuzzi', 'Seguridad', 'Pileta']

    for col in binary_cols:
        df[col] = df[col].astype(str).replace({'No': 0, 'Sí': 1, '0': 0, '1': 1, '0.0': 0, '1.0': 1, '   0' : 0})
        df[col] = df[col].astype(str).replace({'nan': 0}) # In this columns, nan follows the same distribution as 0
        df[col] = pd.to_numeric(df[col], errors='coerce')

    return df

def map_range_errors(df: pd.DataFrame, column: str, min_val: float, max_val: float, value: float) -> pd.DataFrame:
    """
    Map the range errors in the column to a value. Can map to the min, max, or a value.
    Also can cut the values that are not in the range.
    --------------
    params:
    * df(DataFrame): DataFrame
    * column(string): Column to map
    * min_val(float): Min value to consider as a valid value
    * max_val(float): Max value to consider as a valid value
    * value(float/str): Value to map the errors or 'Map' or 'Cut'
    --------------
    returns:
    * df(DataFrame): DataFrame with the fixed column
    """
    df = df.copy()
    mask_area = df[column].between(min_val, max_val)
    if value == 'Map':
        df.loc[~mask_area, column] = df.loc[~mask_area, column].apply(lambda x: min_val if x < min_val else max_val)
    elif value == 'Cut':
        df = df.loc[mask_area]
    else:
        df.loc[~mask_area, column] = value

    return df

def map_missing_errors(df: pd.DataFrame, column: str, value: float) -> pd.DataFrame:
    """
    Map the missing errors in the column to a value. Can map to the mean, median, or a value.
    Also can cut the values that are missing if value is None.
    --------------
    params:
    * df(DataFrame): DataFrame
    * column(string): Column to map
    * value(float/str): Value to map the errors or 'Cut', 'Mean', 'Median'
    --------------
    returns:
    * df(DataFrame): DataFrame with the fixed column
    """
    df = df.copy()
    if value is None:
        df = df.dropna(subset=[column])
    else:
        df[column] = df[column].fillna(value)

    return df

def drop_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop the columns that are not relevant for the model.
    See estudio_features.ipynb for more info.
    --------------
    params:
    * df(DataFrame): DataFrame
    --------------
    returns:
    * df(DataFrame): DataFrame with the dropped columns
    """
    columns_to_drop = ['MesListing', 'Dormitorios', 'Ambientes', 'year', 'id_grid',
                       'TIPOPROPIEDAD', 'SitioOrigen',  'ITE_ADD_NEIGHBORHOOD_NAME',
                       'Cisterna', 'BusinessCenter', 'Recepcion', 'Estacionamiento', 'AreaJuegosInfantiles', 'Chimenea',
                       'Ascensor', 'SalonFiestas', 'PistaJogging', 'EstacionamientoVisitas', 'Lobby', 'LocalesComerciales',
                       'SistContraIncendios', 'AreaParrillas', 'CanchaTennis', 'AreaCine']
    for col in columns_to_drop:
        df.drop(col, axis=1, inplace=True)

    return df

def handle_columns_to_fix(df: pd.DataFrame, train: bool, handle_range: str, handle_missing: str, info_df: dict):
    """
    Handle the columns that need to be fixed. Will call the specific functions to fix the columns.
    --------------
    params:
    * df(DataFrame): DataFrame
    * train(bool): If its training or not
    * handle_range(string): How to handle range errors {Map, Median, Mean, Cut}
    * handle_missing(string): How to handle missing errors {Cut, Median, Mean}
    * info_df(DataFrame): DataFrame to save the info
    --------------
    returns:
    * df(DataFrame): DataFrame with the fixed columns
    * info_df(DataFrame): DataFrame with the info of the columns
    """
    valid_ranges = {'STotalM2': (20, 300), 'SConstrM2': (20, 300),
                    'Banos': (0, 10), 'Cocheras': (0, 5)}
    for column, range_tuple in valid_ranges.items():
        df[column] = np.abs(df[column]) # There are negative values in the dataset, we consider them as human errors.
        min_val = range_tuple[0]
        max_val = range_tuple[1]
        df, info_df = handle_generic_column(df, column, min_val, max_val, train, handle_range, handle_missing, info_df)

    return df, info_df

def preprocess(df: pd.DataFrame, file_name: str, train: bool = True, handle_range: str ="Median", 
               handle_missing: str = "Cut") -> pd.DataFrame:
    """
    Preprocess the dataframe. Will call the specific functions to preprocess the dataframe.
    See estudio_features.ipynb for more context.
    --------------
    params:
    * df(DataFrame): DataFrame
    * file_name(string): Name of the file to save/load the info
    * train(bool): If its training or not
    * handle_range(string): How to handle range errors {Map, Median, Mean, Cut}
    * handle_missing(string): How to handle missing errors {Cut, Median, Mean}
    --------------
    returns:
    * df(DataFrame): DataFrame with the fixed columns
    """
    df = df.copy()
    path = '../data/preprocessing_data/'
    info_df_name = f'{file_name}.csv'
    mean_encoding_df_name = f'{file_name}_mean_encoding.csv'

    df = drop_columns(df)

    if train:
        info_df = pd.DataFrame(columns=['Column', 'Min', 'Max', 'Mean', 'Median'])
        mean_encoding_df = pd.DataFrame(columns=['Column', 'Means', 'Centroids'])
        mean_encoding_df['Centroids'] = mean_encoding_df['Centroids'].astype(object)

    else:
        info_df = pd.read_csv(path + info_df_name)
        mean_encoding_df = pd.read_csv(path + mean_encoding_df_name)

    df, info_df = handle_columns_to_fix(df, train, handle_range, handle_missing, info_df)

    df, info_df = handle_Antiguedad_column(df, train, handle_range, handle_missing, info_df)

    df = handle_binary_cols(df)

    df, mean_encoding_df = handle_categorical_cols(df, train, mean_encoding_df)

    if train:
        info_df.to_csv(path + info_df_name, index=False)
        mean_encoding_df.to_csv(path + mean_encoding_df_name, index=False)

    return df