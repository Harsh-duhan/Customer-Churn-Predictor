# Customer Churn Predictor

Flask deployment for a Telco customer churn model. The canonical entrypoint is
`app.py`; 

## Local Run

```powershell
.\.env\Scripts\python.exe train_model.py
.\.env\Scripts\python.exe serve.py
```

Open `http://127.0.0.1:8080`.

## Test

```powershell
.\.env\Scripts\python.exe -m unittest tests.test_app -v
```

## Docker

```powershell
docker build -t churn-predictor .
docker run -p 5000:5000 churn-predictor
```

Open `http://127.0.0.1:5000`.

## Endpoints

- `GET /` renders the prediction form.
- `POST /` returns an HTML prediction result.
- `POST /predict` accepts JSON customer fields and returns prediction JSON.
- `GET /health` returns app and model readiness.
