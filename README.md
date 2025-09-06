# 🚘 Car Price Prediction with Random Forest

This project uses a **Random Forest Regressor** to predict car prices based on features such as brand, fuel type, body style, engine specifications, and more. The dataset undergoes **data cleaning, feature engineering, preprocessing, scaling, and one-hot encoding** before model training and evaluation.

---

## 📂 Project Structure

├── car_price_pre.py # Main script (cleaning, preprocessing, training, evaluation)
├── CarPrice.csv # Dataset (car details with price)
├── requirements.txt # Dependencies
└── README.md # Project documentation
---

## ⚙️ Requirements

Install dependencies using:

```bash

pip install -r requirements.txt

🚀 How to Run

Clone the repository:

git clone https://github.com/omarfoud/car-price-prediction-preprocessed.git

cd car-price-prediction-preprocessed

Run the script:

python car_price_pre.py

Outputs:

Console prints:

Dataset cleaning summary

Features before & after encoding

Train/test split info

Model training status

Model performance metrics (R², MAE, RMSE)

Example predictions vs actual values

🔬 Approach

Data Cleaning:

Removed car_ID column (just index).

Extracted brand name from CarName.

Corrected brand typos (maxda → mazda, vw → volkswagen, etc.).

Converted text numbers (two, four, etc.) to integers.

Preprocessing:

Dropped CarName column after extracting brand.

One-hot encoding of categorical variables.

Standard scaling for numerical columns.

Model:

Random Forest Regressor (n_estimators=100, random_state=42).

Evaluation Metrics:

R² Score

Mean Absolute Error (MAE)

Root Mean Squared Error (RMSE)

📊 Example Output


--- MODEL PERFORMANCE ON TEST DATA ---
R-squared (R²) Score: 0.92
Mean Absolute Error (MAE): $1,235.45
Root Mean Squared Error (RMSE): $2,134.78

--------------------------------------


--- Example Predictions vs. Actual Prices ---
   Actual Price  Predicted Price  Difference
0      13495.0          13200.45       294.55
1      16500.0          16832.17      -332.17
2      13950.0          14025.32       -75.32
...
(Scores may vary depending on train-test split.)

📌 Dataset

The dataset (CarPrice.csv) contains details of various cars including:

brand (extracted from CarName)

fueltype

aspiration

doornumber

carbody

drivewheel

enginelocation

wheelbase, carlength, carwidth, carheight

curbweight, enginesize, boreratio, stroke, compressionratio

horsepower, peakrpm, citympg, highwaympg

price (target variable)

🤝 Contribution

Contributions are welcome! Open an issue or submit a pull request to improve the project.

