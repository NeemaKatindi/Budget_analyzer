import

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')

@app.route('/form')
def form():
    return render_template('form.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(request.url)

    file = request.files['file']
    if file.filename == '':
        return redirect(request.url)

    if file:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)

        # Load data
        df = pd.read_csv(file_path)

        # Run EDA
        eda_results = run_eda(file_path)

        # Assume user selects the last column as target
        target_col = df.columns[-1]
        model_results = train_model(df, target_col)

        return render_template(
            'result.html',
            plots=eda_results["plots"],
            summary_table=eda_results["summary"],
            model_metrics=model_results  # full dict
        )

    return redirect(request.url)

if __name__ == '__main__':
    app.run(debug=True)
