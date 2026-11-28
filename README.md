# Automobile Fuel Efficiency Predictor

A small Flask web app that estimates a car's fuel efficiency in miles per gallon (MPG) from its horsepower. The project also includes a Jupyter notebook for exploring the dataset and training models.

## Requirements

- Python 3.10 or newer
- The packages listed in `requirements.txt`

## Run the web app on Windows

Open PowerShell in this project folder and run:

```powershell
py -m venv .venv
\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser. Enter a positive horsepower value and choose **Predict MPG**. Keep the terminal window open while using the app; press `Ctrl+C` there to stop it.

The app loads the trained model from `mpg_model.h5` in the project folder. It expects one input: horsepower. The form is designed to match that model. This is a simple estimate, not a vehicle rating or guarantee.

## Project files

- `app.py` — Flask routes and model prediction
- `templates/index.html` — web form and prediction display
- `mpg_model.h5` — trained Keras model used by the app
- `fuel_efficiency.ipynb` — data exploration and model training notebook
- `dataset/auto-fuel (1).data` — input data used by the notebook
- `requirements.txt` — Python package versions
- `fix_h5_normalization.py` — utility script for repairing certain saved normalization weights

## Train or explore the model

Start Jupyter from the project folder:

```powershell
jupyter notebook fuel_efficiency.ipynb
```

The notebook saves `mpg_model.h5` when its final model-saving cell runs. The current app uses the horsepower-only model (`hpmodel`), so keep its one-feature input in sync with the web form if you change or retrain the model.

## Git note

The `.gitignore` file excludes the local `fuel/` Python environment, cache files, notebook checkpoints, and backup files. Re-create an environment from `requirements.txt` on another computer instead of committing the local environment folder.
