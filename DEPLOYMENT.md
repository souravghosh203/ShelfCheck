# ShelfCheck deployment

Production viewer: <https://shelfcheck-delta.vercel.app>

GitHub repository: <https://github.com/souravghosh203/ShelfCheck>

The Vercel deployment serves the existing `viewer3d` UI with the saved real inference report and its annotated shelf image. It is a static deployment. To upload a new shelf image and run detection, DINOv2 recognition, planogram compliance, and violation analysis, use the local Python backend:

```powershell
python scripts/serve_viewer.py
```

Then open <http://127.0.0.1:8000>. See the README for environment setup and model/index details. New audits are written to `results/audits/`.

## Redeploy

After installing the Vercel CLI and linking the project, deploy the static viewer with:

```powershell
npx vercel deploy --prod --yes --archive=tgz
```

`.vercelignore` excludes local data, model artifacts, environments, and audit outputs from the upload.
