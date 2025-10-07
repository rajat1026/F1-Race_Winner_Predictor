🏎️ F1 Race Winner Predictor

A lightweight **Formula 1 race winner prediction** tool built with **FastF1**, **LightGBM** and **Python**.  
This project leverages historical racing telemetry, driver statistics and machine learning to estimate the probability of a driver winning a race.  

---

## 🚀 Features
- 🧠 **ML-based predictions** using LightGBM
- 🏁 **FastF1 integration** for real-time race and telemetry data
- 📊 Outputs driver win probabilities in JSON format
- ⚙️ Modular structure — train, predict, and evaluate independently
- 💾 Includes sample prediction output

---

## 🧩 Project Structure

├── f1_winner_predictor.py # Core prediction script
├── prediction.json # Sample prediction output
├── requirements.txt # Dependencies (create this file if not present)
├── README.md # Project documentation
└── cache/ # FastF1 cache


---

## 🧠 Tech Stack
| Category | Technology |
|-----------|-------------|
| Data & ML | FastF1, pandas, numpy, LightGBM, scikit-learn |
| Language | Python 3.8+ |
| Model Persistence | joblib |
| Environment | Local / Jupyter / PyCharm |

---

## ⚙️ Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/rajat1026/f1-Race_Winner_Predictor.git
cd f1-Race_Winner_Predictor

2️⃣ Create a virtual environment (recommended)

python -m venv venv
venv\Scripts\activate     # on Windows
# or
source venv/bin/activate  # on macOS/Linux

3️⃣ Install dependencies

fastf1
pandas
numpy
lightgbm
scikit-learn
joblib

🏁 Usage

Run the predictor
python f1_winner_predictor.py

This will:

Fetch recent F1 race data via FastF1
Preprocess and extract features
Run the LightGBM model
Output predictions in prediction.json

📈 Future Improvements

 Implement driver/team embeddings for feature enhancement
 Add live telemetry integration
 Deploy as a Streamlit dashboard
 Model explainability with SHAP values

🧑‍💻 Author

Rajat Ranjan
📍 Product Manager & Motorsport Enthusiast
📧 rajat.ranjan20@gmail.com
🌐 LinkedIn Profile- https://www.linkedin.com/in/rajat-ranjan-70a12632/

⚖️ License

This project is licensed under the MIT License

⭐️ Support

If you found this project interesting:

Give it a ⭐ on GitHub
Open issues or suggestions — contributions are always welcome!

