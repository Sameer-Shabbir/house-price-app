from pydantic import BaseModel, ConfigDict, Field


class HouseFeatures(BaseModel):
    """Input features for one California census block group.

    Any value outside these ranges is rejected with HTTP 422
    before it reaches the model.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "med_inc": 8.3252,
                "house_age": 41.0,
                "ave_rooms": 6.984,
                "ave_bedrms": 1.024,
                "population": 322.0,
                "ave_occup": 2.556,
                "latitude": 37.88,
                "longitude": -122.23,
            }
        }
    )

    med_inc: float = Field(..., gt=0, le=20, description="Median income in $10,000s")
    house_age: float = Field(..., ge=0, le=100, description="Median house age in years")
    ave_rooms: float = Field(..., gt=0, le=200, description="Average rooms per household")
    ave_bedrms: float = Field(..., gt=0, le=50, description="Average bedrooms per household")
    population: float = Field(..., ge=1, le=50_000, description="Block group population")
    ave_occup: float = Field(..., gt=0, le=1_500, description="Average household members")
    latitude: float = Field(..., ge=32, le=42, description="Latitude (California)")
    longitude: float = Field(..., ge=-125, le=-114, description="Longitude (California)")

    def to_row(self) -> list[float]:
        # Same order as FEATURES in train.py
        return [
            self.med_inc, self.house_age, self.ave_rooms, self.ave_bedrms,
            self.population, self.ave_occup, self.latitude, self.longitude,
        ]


class PredictionResponse(BaseModel):
    predicted_price: float = Field(..., description="Predicted median house value in USD")
    model: str
