from pathlib import Path
import shutil
import textwrap

root = Path(r'd:\Kiran\major project - Copy\major project - Copy')
(root / 'src').mkdir(exist_ok=True)
(root / 'models').mkdir(exist_ok=True)
(root / 'data').mkdir(exist_ok=True)
(root / '.streamlit').mkdir(exist_ok=True)

for name in ['model.pkl', 'scaler.pkl', 'columns.pkl', 'employe.csv']:
    src = root / name
    if name in {'model.pkl', 'scaler.pkl', 'columns.pkl'}:
        dst = root / 'models' / name
    else:
        dst = root / 'data' / name
    if src.exists() and not dst.exists():
        shutil.move(str(src), str(dst))

app_path = root / 'app.py'
src_app_path = root / 'src' / 'app.py'
if app_path.exists():
    src_app_path.write_text(app_path.read_text(encoding='utf-8'), encoding='utf-8')
    wrapper = textwrap.dedent('''
    from src.app import main

    if __name__ == "__main__":
        main()
    ''')
    app_path.write_text(wrapper, encoding='utf-8')

(root / 'src' / '__init__.py').write_text('', encoding='utf-8')
(root / '.streamlit' / 'config.toml').write_text(
    '[server]\nheadless = true\nenableCORS = false\nenableXsrfProtection = false\n',
    encoding='utf-8',
)
(root / '.gitignore').write_text(
    'venv/\n__pycache__/\n*.pyc\n.ipynb_checkpoints/\n.streamlit/secrets.toml\n',
    encoding='utf-8',
)
(root / 'README.md').write_text(
    '# Employee Attrition Prediction\n\n'
    'A Streamlit app that predicts whether an employee is likely to leave the company based on HR features.\n\n'
    '## Run locally\n\n'
    '```bash\npip install -r requirements.txt\nstreamlit run app.py\n```\n\n'
    '## Deployment\n\n'
    'This project is structured for deployment on Streamlit Cloud or similar platforms.\n',
    encoding='utf-8',
)
(root / 'requirements.txt').write_text(
    'streamlit>=1.35.0\njoblib>=1.4.0\nnumpy>=1.26.0\n',
    encoding='utf-8',
)
