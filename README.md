# House Price App

A FastAPI service that estimates median house values for California districts, using a Random Forest trained on the 1990 California Housing census data. It runs in Docker as a non-root user.

## Run

```bash
docker compose up -d --build
docker compose exec web python -m pytest -v
```

- http://localhost:8000 — web form
- http://localhost:8000/docs — Swagger UI
- http://localhost:8000/health — health check

The model is trained during the image build (`train.py`), so the build needs internet access to download the dataset.

## API

`POST /predict` takes the eight features as JSON numbers:

```json
{
  "med_inc": 8.3, "house_age": 41, "ave_rooms": 6.9, "ave_bedrms": 1,
  "population": 322, "ave_occup": 2.5, "latitude": 37.88, "longitude": -122.23
}
```

and returns `{"estimated_price": ...}` in USD.

Requests with missing fields, extra fields, strings instead of numbers, or out-of-range values (e.g. `house_age` below 1) are rejected with `422` by the Pydantic schema in `app/schemas.py`.
