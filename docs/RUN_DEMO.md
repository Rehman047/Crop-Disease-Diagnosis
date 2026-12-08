# Run the demo on a clean laptop

The demo takes a leaf photo and an optional short note. It answers with a disease name and a confidence, or says "not sure". It runs on a normal laptop CPU. It needs no GPU, and after the first install it needs no internet.

## What you need

- Python 3.12 (3.11 should also work; 3.12 is what was tested).
- About 2 GB of free disk space for the Python packages and the demo files.
- Two things from the team: the project folder (the git repository) and `demo_bundle.zip` (under 100 MB). The bundle holds the model weights and settings; it is not stored in git because it has weights.

## Steps

1. **Open a terminal** in the project folder (the folder that contains `app/`, `src/` and `configs/`).
2. **Unzip the bundle** into that same folder, so that a folder called `demo_bundle` sits next to `app/`:
   - Linux or Mac: `unzip demo_bundle.zip`
   - Windows: right-click the zip, "Extract All", and choose the project folder.
   Check that `demo_bundle/bundle.json` exists.
3. **Make a clean Python environment and install the packages** (needs internet this one time):
   ```
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt -r requirements-demo.txt
   ```
   On a laptop without a GPU this installs the CPU version of PyTorch automatically if you use the PyTorch CPU index; if the install is very large, use
   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` first and then the line above.
4. **Start the demo**:
   ```
   streamlit run app/streamlit_app.py --browser.gatherUsageStats false
   ```
   The terminal prints a link such as `http://localhost:8501`. Your browser opens it. If it does not, copy the link into the browser. The server itself is ready within a few seconds.
5. **If the bundle is somewhere else**, tell the app where it is before starting: `DEMO_BUNDLE=/path/to/demo_bundle streamlit run app/streamlit_app.py` (Windows PowerShell: `$env:DEMO_BUNDLE="C:\path\demo_bundle"` first).

## What to click

1. In the left bar, **choose the model**. The first one is the final lab-only design (three models averaged). The other options are a single model, a small INT8 model and, if it is in the bundle, the field-adapted model. The field-adapted model is an extension: it was fine-tuned on a slice of field photos and the page says so.
2. **Give a photo**: drag a JPG or PNG leaf photo onto "Upload a leaf photo", or open the list below it and pick one of the example photos.
3. **Optional note**: type what you see (for example the crop name and the spots), or press "Example note 1, 2 or 3". The notes in this project are synthetic, so a note helps less than a clear photo.
4. Read the **Result** tab: the answer (or "NOT SURE"), the confidence, the three most likely diseases and a photo-quality panel. If the photo is blurry, dark, too bright or tiny, the panel tells you to retake it.
5. Tick **Show explanation** to see a Grad-CAM heat map (where the model looked). It is not available for the INT8 model. Tick **Compare with image only** to see what the answer is without your note. The **Speed and size** tab shows how long this photo took on your machine.
6. Read the **Limits** panel at the bottom. The demo is a decision aid, not a substitute for an agronomist.

## If it is slow

- The first photo after you start, or after you switch the model, is slower because the model weights are loaded then. Later photos are fast. The timings measured on the test laptop are in `docs/demo_test_log.md`.
- Close other heavy programs. Do not tick "Show explanation" or "Compare with image only" unless you need them; each one adds work.
- Choose the "single model" option instead of the three-model ensemble. It does less work per photo.
- Make sure the packages are the CPU builds of PyTorch (step 3). If you see a CUDA error, run with `CUDA_VISIBLE_DEVICES=""` in front of the command.

## Run it with no internet

Nothing in the demo calls the internet while it runs: the weights come from `demo_bundle/`, no pre-trained weights are downloaded, and photos are processed in memory and not stored. Only the install in step 3 needs internet. To prepare a machine that will never be online:

1. On a machine with internet, run: `pip download -r requirements.txt -r requirements-demo.txt -d wheels` (use the same Python version and operating system as the offline laptop).
2. Copy the `wheels` folder, the project folder and `demo_bundle.zip` to the offline laptop.
3. On the offline laptop: `pip install --no-index --find-links wheels -r requirements.txt -r requirements-demo.txt`, then step 2 and steps 4 onward above.
The browser must run on the same laptop (`http://localhost:8501`); that does not need internet either.

## If something goes wrong

- "demo bundle not found": the `demo_bundle` folder is not next to `app/`; do step 2 again or set `DEMO_BUNDLE`.
- "This file could not be read as a picture": the file is not a JPG or PNG, or the upload was cut short. Choose another file.
- A message that a weight file does not match its recorded hash: the bundle is damaged. Copy `demo_bundle.zip` again.
- To rebuild the bundle (needs the project's result files and the local PlantVillage images): `python -m src.export_demo --results results --pv-root <PlantVillage color folder>`. It runs a check that the demo reproduces the saved model outputs and refuses to finish if the check fails.
