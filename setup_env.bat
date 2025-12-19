@echo off
echo Dang tao moi truong ao (virtual environment)...
python -m venv venv

echo Kich hoat moi truong...
call venv\Scripts\activate

echo Dang cai dat cac thu vien can thiet tu requirements.txt...
pip install -r requirements.txt

echo.
echo Hoan tat! De kich hoat moi truong sau nay, hay chay: venv\Scripts\activate
echo Sau do ban co the chay lenh train: python train.py --dataset diabetes --use-goa
pause
