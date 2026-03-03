import pandas as pd
from sklearn.model_selection import train_test_split
import joblib

def load_data(fname):
    """
    Load csv file into dataframe

    Parameters :
    fname : str
        file location

    Returns :
    Data : pd.Dataframe
        loaded data
    """

    data = pd.read_csv(fname)

    print(f"Data Shape : {data.shape}")

    return data


def split_input_output(data,target_col):
    """
    Split the input(X) and output(Y)

    Parameters :
    data : pd.DataFrame
        the dataset
    target_col : str
        the output column

    Returns :
    X : pd.DataFrame
        The input data
    y : pd.DataFrame
        The output data
    """
    y = data[target_col]
    X = data.drop(columns =[target_col])

    print(f"Original data shape : {data.shape}")
    print(f"X data shape : {X.shape}")
    print(f"y data shape : {y.shape}")
    return X,y

def split_train_test(X,y,test_size,random_state = None):
    """
    Split the train and test set.

    Parameters:
    ----------
    X : pd.DataFrame
        The input data.

    y : pd.Series
        The output data.

    test_size : float
        The proportion of test set.

    random_state : int
        For reproducibility

    Returns:
    -------
    X_train, X_test : pd.DataFrame
        The train and test input.

    y_train, y_test : pd.Series
        The train and test output.
    """

    X_train, X_test, y_train, y_test = train_test_split(
                                        X,y,
                                        test_size = test_size,
                                        random_state = random_state,
                                        stratify = y
                                    )
    print(f"X train shape : {X_train.shape}")
    print(f"X test shape : {X_test.shape}")
    print(f"y train shape : {y_train.shape}")
    print(f"y test shape : {y_test.shape}")

    return X_train,X_test,y_train,y_test

def serialize_data(data,path):
    """
    Save the data with joblib 

    Parameters:
    ----------
    data : any
        data that will be serialized

    path : str
        path to save the data.

    Returns:
    -------
    """
    joblib.dump(data,path)


def deserialize_data(path):
    """
    Deserialize data 

    Parameters:
    ----------

    path : str
        path into the data.

    Returns:
    -------
    data : any
        deserialized data
        
    """
    return joblib.load(path)