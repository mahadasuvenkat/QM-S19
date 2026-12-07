# E-Commerce Profitability Decision Support

An interactive **Streamlit** decision-support web application for diagnosing e-commerce profitability drivers, exploring segment performance, running what-if sensitivity scenarios, and goal-seeking operational targets.

## Features

- **In-Memory CSV Upload & Validation**: Accepts any compatible e-commerce orders CSV, validates required columns and data types, standardizes common city aliases (e.g., `Bangalore` → `Bengaluru`), and keeps all uploaded data strictly in session memory without writing to disk or sharing across sessions.
- **Executive Overview & Financial Reconciliation**: Reconciles Gross Sales, Discounts, Billed Net Sales, Refunded Sales (from returns), Realized Net Sales, COGS, Delivery Cost, Return Handling Cost, and Contribution Profit, with dynamic **Management Insights** computed directly from the uploaded data.
- **Profitability Drivers & Segments**: Interactive breakdowns by Campaign, Category, Product, Sales Channel, and City, plus return-reason loss analysis and delivery SLA diagnostics.
- **What-If & Goal-Seeking Solver**: Evaluate combined interventions (discount caps, discount cuts, return-rate reduction, unit cost and delivery cost changes, optional volume elasticity) and solve for target Contribution Profit or Realized Net Sales Margin while distinguishing feasible targets from proven unattainable ones.
- **Prioritized Action Plan & Data Quality Audit**: Ranks single-lever interventions by estimated profit impact and summarizes in-memory data-cleaning checks.

## Local Setup & Execution (Python 3.11)

1. Create and use a project-specific virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(On macOS/Linux, use `.venv/bin/python -m pip install -r requirements.txt`.)*

2. Launch the Streamlit application:
   ```powershell
   .venv\Scripts\python.exe -m streamlit run app.py
   ```
   *(On macOS/Linux, use `.venv/bin/python -m streamlit run app.py`.)*

3. Open the local URL shown in the terminal (typically `http://localhost:8501`) and upload a compatible CSV file via the sidebar.

## Cloud Deployment (Streamlit Community Cloud)

- Push `app.py`, `analytics.py`, `requirements.txt`, `.python-version` (`3.11`), `.gitignore`, and `README.md` to GitHub (do **not** commit datasets, `.venv/`, or secrets).
- Connect the repository in Streamlit Community Cloud, set the main file path to `app.py`, and deploy.
