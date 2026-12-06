# MiniMind 在线体验

Streamlit app for the locally trained MiniMind-3 64M SFT checkpoint.

## Local run

```bash
pip install -r webapp/requirements.txt
streamlit run webapp/app.py
```

The app loads `out/full_sft_768.pth` when present.

## Public deployment

The trained checkpoint is about 138 MB. Upload it as a GitHub Release asset named `full_sft_768.pth` instead of committing it as a regular Git file. Set the Streamlit Community Cloud secret `MINIMIND_MODEL_URL` to the asset's direct download URL, then deploy `webapp/app.py` from the `master` branch. Dependency file: `webapp/requirements.txt`.
