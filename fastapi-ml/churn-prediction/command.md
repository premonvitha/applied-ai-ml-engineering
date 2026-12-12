## Activate the virtual environment

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& "E:\FAST_API\fast-api\Scripts\Activate.ps1"
```

## Check the Python command

```powershell
Get-Command Python
```

## Upgrade PIP within Venv
```powershell
python -m pip install --upgrade pip
```
