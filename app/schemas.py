from pydantic import BaseModel, ConfigDict, Field


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid",
        strict=True, allow_inf_nan=False)

    med_inc: float = Field(gt=0)
    house_age: float = Field(ge=1, le=100)
    ave_rooms: float = Field(gt=0)
    ave_bedrms: float = Field(gt=0)
    population: float = Field(gt=0)
    ave_occup: float = Field(gt=0)
    latitude: float = Field(ge=32, le=42)
    longitude: float = Field(ge=-125, le=-114)


class Prediction(BaseModel):
    estimated_price: float
