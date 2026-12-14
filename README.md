# House Price App

A FastAPI service that predicts median house values for California districts, using a scikit-learn model trained on the 1990 California Housing census data. It's packaged as a Docker image that runs as a non-root user.

## Run locally

```bash
docker compose up -d --build
```

Then open:

- http://localhost:8000 — web form
- http://localhost:8000/docs — Swagger UI
- http://localhost:8000/health — health check

The model is trained during the image build (`train.py`), so the first build takes a minute or so.

## API

`POST /predict`

```json
{
  "med_inc": 8.3252,
  "house_age": 41,
  "ave_rooms": 6.984,
  "ave_bedrms": 1.024,
  "population": 322,
  "ave_occup": 2.556,
  "latitude": 37.88,
  "longitude": -122.23
}
```

Response:

```json
{ "predicted_price": 452600.0, "model": "RandomForestRegressor" }
```

Invalid input (e.g. a negative `house_age`) is rejected with `422 Unprocessable Entity` by the Pydantic schema in `app/schemas.py`.

## Project layout

```
app/
  main.py        FastAPI app, loads the model on startup
  schemas.py     request/response validation
  static/        web form
train.py         trains and saves the model
Dockerfile       multi-stage build, non-root runtime
docker-compose.yml
```
