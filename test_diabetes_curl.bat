@echo off
echo Testing Diabetes Prediction Endpoint...
curl -X POST "http://localhost:8000/predict/diabetes" ^
     -H "Content-Type: application/json" ^
     -d @diabetes_test.json
echo.
pause
