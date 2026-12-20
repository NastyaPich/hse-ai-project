import math

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from service.schemas import Property

VERSION = "checkpoint3-ridge-alpha1000"
HOUSING = ["floorAreaSqM", "bedrooms", "bathrooms", "livingRooms"]


def predict_price(model: Pipeline, property_data: Property) -> float:
    row = {key: value if value is not None else np.nan
           for key, value in property_data.model_dump().items()}
    # Характеристики жилья обязательны в API, поэтому эти индикаторы равны нулю.
    row.update({f"{key}_missing": 0 for key in HOUSING})
    log_price = float(model.predict(pd.DataFrame([row]))[0])
    # Отклоняем численно непредставимые значения. Не подменяем прогноз заглушкой.
    try:
        price = math.exp(log_price)
    except OverflowError:
        raise ValueError("Прогноз вышел за пределы числового диапазона") from None
    if not math.isfinite(price) or price <= 0:
        raise ValueError("Прогноз вышел за пределы числового диапазона")
    return round(price, 2) if price >= 0.01 else price
