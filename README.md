# Test_TanitIA

**IVF Response Prediction Application**

This project is an AI-powered application to predict IVF (In Vitro Fertilization) treatment responses based on patient data. Users can either upload patient PDFs or manually enter patient information to get predictions.

---

## Project Structure

```
Test_TanitIA/
│
├─ data/
│  ├─ raw/                # Original patient data and sample PDFs
│  └─ processed/          # Cleaned and preprocessed data files
│
├─ src/
│  ├─ api/                # FastAPI backend for predictions
│  ├─ model/              # Machine learning models and scripts
│  ├─ preprocessing/      # Data cleaning, feature engineering, PDF extraction
│  └─ ui/                 # React frontend
│
├─ requirements.txt       # Python dependencies for backend
├─ README.md              # Project documentation
└─ .gitignore             # Files/folders to ignore in Git
```

---

## Features

* Upload patient PDF reports for automatic data extraction
* Manual entry of patient information
* Predict patient response to IVF treatment using ML models
* Display probability distributions for predictions
* Interactive React UI for smooth user experience

---

## Technologies Used

* **Backend**: Python, FastAPI, Pandas, Scikit-learn
* **Frontend**: React, Lucide icons, Vite
* **Machine Learning**: Random Forest, Gradient Boosting, Logistic Regression
* **Data Handling**: CSV, PDF extraction

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/inesbouderbela/Test_TanitIA.git
cd Test_TanitIA
```

2. Create a virtual environment and install dependencies:

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# or
source venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
```

3. Start the backend server:

```bash
cd src/api
uvicorn app:app --reload --port 8000
```

4. Start the frontend:

```bash
cd src/ui
npm install
npm run dev
```

---

## Usage

1. Open the React UI in your browser (usually at `http://localhost:5173`)
2. Choose between PDF upload or manual entry mode
3. Fill in the patient information or upload the PDF
4. Click **Generate AI Prediction** to view results

---

## License

This project is open-source and available under the MIT License.

---

## Contact

Ines Bouderbela – [GitHub](https://github.com/inesbouderbela)
