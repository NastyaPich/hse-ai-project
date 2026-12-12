from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

Positive = Annotated[float, Field(gt=0)]
NonNegative = Annotated[float, Field(ge=0)]
Room = Annotated[int, Field(ge=1, le=9)]
Category = Annotated[str, Field(min_length=1, max_length=80)]


class Property(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    floorAreaSqM: Annotated[float, Field(gt=10, lt=499)]
    bedrooms: Room
    bathrooms: Room
    livingRooms: Room
    sale_year: Annotated[int, Field(ge=1995, le=2100)]
    sale_month: Annotated[int, Field(ge=1, le=12)]
    pt_group: Category
    tenure: Category
    currentEnergyRating: Category
    outcode: Category
    borough: Category | None = None
    prev_sale_price: Positive | None = None
    prev_price_adj: Positive | None = None
    prev_sale_gap_months: NonNegative | None = None
    dist_charing_cross_km: NonNegative | None = None
    dist_canary_wharf_km: NonNegative | None = None
    dist_nearest_centre_km: NonNegative | None = None
    dist_subcentre_km: NonNegative | None = None
    dist_station_km: NonNegative | None = None
    dist_tube_km: NonNegative | None = None
    n_addr_500m: NonNegative | None = None
    knn20_prev_med_logppsm: float | None = None
    imd_score: NonNegative | None = None
    crime_decile: Annotated[float, Field(ge=1, le=10)] | None = None
    living_env_decile: Annotated[float, Field(ge=1, le=10)] | None = None


class Info(BaseModel):
    purpose: str
    model: str
    currency: str
    training_period: str


class Health(BaseModel):
    status: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class Forecast(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    price_gbp: float
    model_version: str
    created_at: datetime
    latency_ms: float


class Stats(BaseModel):
    count: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


class Deleted(BaseModel):
    deleted: int
