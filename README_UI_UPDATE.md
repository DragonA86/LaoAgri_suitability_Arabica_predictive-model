# Apply this UI overlay

This archive contains new/replacement UI files only. It deliberately does not include or overwrite the original model, data, outputs, training code or dependencies. Extract into the root of a fresh clone of DragonA86/LaoAgri_suitability_Arabica_predictive-model (including hidden .streamlit folder). Existing src/, models/, data/, outputs/, requirements.txt and documentation must remain.

```bash
git pull origin main
git switch -c feature/ui-redesign
```

Extract the archive into the repository root, replacing app.py. Activate the existing Python 3.12 environment and run:

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Check five pages in both language settings, desktop/mobile widths, empty map filter, all downloads, and identical site predictions for the same inputs on old and new UI. Validate the original app and new app with the same artifact versions. Confirm that cloud RAM remains acceptable, that no sample values are displayed, and that navigation works after switching language. Then commit and push the branch and open a pull request. Do not merge until verified.

Validation performed here: Python syntax compilation and static source checks. Streamlit is unavailable in the build container and the existing trained artifacts are not bundled in this overlay; actual Streamlit rendering, prediction parity, cloud memory and mobile layout have not been tested here. No GitHub changes were made.
