# Traffic Inspector: Beginner's Guide

A web app that reads network-connection records and says **normal** or **attack** (DoS, Probe, R2L, U2R), and shows *why*.
Built from the paper "Enhanced intrusion detection in cybersecurity through dimensionality reduction and explainable AI" (Sci. Rep. 2025), trained on your `KDDTrain_.txt`.

---

## Part 0: The big picture (read this first)

An **Intrusion Detection System (IDS)** is like a security guard watching network traffic. Each "connection" (one computer talking to another) is described by 41 numbers/words, e.g. how long it lasted, how many bytes were sent, how many errors happened. The guard has learned from 125,973 labelled examples which patterns look like attacks.

The project has 3 layers:

```
 YOU (browser)  ──►  frontend/index.html   (what you see: buttons, tables, charts)
                          │  sends data over the internet (HTTP) to...
                          ▼
                     backend/app.py        (the "waiter": receives data, asks the model, returns the answer)
                          │  uses...
                          ▼
              backend/model/ids_model.joblib  (the "brain": already trained, saved in a file)
```

| File | What it does (plain English) |
|---|---|
| `backend/ids_core.py` | Shared toolbox: the 41 column names, the cleaning steps, the model wrapper, and the CSV reader. Both training and the server use it so they never disagree. |
| `backend/train.py` | The "school". Reads the dataset, picks the best features, teaches the model, tests it, saves everything into `backend/model/`. |
| `backend/model/` | The saved brain (`ids_model.joblib`) plus its report card (`metrics.json`) and example rows (`samples.json`). |
| `backend/app.py` | The web server. Serves the page and answers 4 questions: analyze, explain, model info, samples. |
| `frontend/index.html` | The web page. Pure HTML+CSS+JavaScript; no installs needed. |
| `backend/train_deep_colab.py` | **Optional.** The paper's CNN-BiGRU-Attention network (needs TensorFlow). |
| `render.yaml`, `backend/requirements.txt` | Deployment settings: tell the hosting site what to install and how to start. |
| `data/KDDTrain_.txt` | Your training data. Only needed if you re-train. |

**How the paper maps to the code**

| Paper step | In this project |
|---|---|
| Mean normalization (Eq. 1) | `Preprocessor` in `ids_core.py` |
| MVO feature selection (Eqs. 2-7, α = 0.9) | MVO loop in `train.py`: picked **15 of 41** features |
| CNN-BiGRU-AM classifier | Optional `train_deep_colab.py`. The app itself uses a Random Forest (see "Honest limits") |
| ALO hyper-parameter tuning | Not implemented |
| SHAP explanations | "Why did it decide that?" panel uses an occlusion-based SHAP-style method |

---

## Part 1: Install the tools (one time, ~15 min)

1. **Python 3.12** (3.11+ works). Download from https://www.python.org/downloads/.
   - **Windows: tick the box "Add Python to PATH"** on the first installer screen. Forgetting this is the #1 beginner problem.
   - Check it worked: open a terminal (Windows: press the Windows key, type `cmd`, Enter; Mac: open "Terminal") and type `python --version` (on Mac/Linux you may need `python3 --version`).
2. **VS Code** (a free text editor): https://code.visualstudio.com/ . Optional but makes life easier.
3. **Git** (for deployment later): https://git-scm.com/downloads .

> A *terminal* is a window where you type commands instead of clicking. Every command in this guide goes there. Press Enter after each.

---

## Part 2: Run it on your computer

1. **Unzip** `ids-project.zip`. You get a folder `ids-project`.
2. **Open a terminal inside it.** In VS Code: File → Open Folder → pick `ids-project`, then Terminal → New Terminal. Or on Windows, open the folder, click the address bar, type `cmd`, Enter.
3. **Go into the backend folder:**
   ```
   cd backend
   ```
4. **Create a virtual environment** (a private box for this project's libraries so they don't clash with other things):
   ```
   python -m venv venv
   ```
5. **Turn it on:**
   - Windows: `venv\Scripts\activate`
   - Mac/Linux: `source venv/bin/activate`

   You should now see `(venv)` at the start of the line. (Do step 5 again whenever you open a new terminal.)
6. **Install the libraries:**
   ```
   pip install -r requirements.txt
   ```
   This reads `requirements.txt` (a shopping list) and downloads everything. Takes 1-3 minutes.
7. **Start the app:**
   ```
   python app.py
   ```
   It prints that it is running on port 5000.
8. **Open your browser** at **http://localhost:5000**. 🎉
9. **Try it:** click an example button such as **DoS attack** → **Analyze traffic**. Click a red row in the table to see the explanation. Then try uploading a real file: the first 2,000 lines of `data/KDDTrain_.txt` work great.

To stop the app: click the terminal and press `Ctrl + C`.

### If it says "version mismatch" or fails to load the model
The saved brain must be opened with the same scikit-learn version that built it. `requirements.txt` pins the same versions, so it normally just works. If you used a different Python and see an error, simply **re-train** (Part 3). That creates a fresh brain that matches your machine.

---

## Part 3: (Optional) Train the model yourself

Still inside `backend` with `(venv)` on:
```
python train.py --data ../data/KDDTrain_.txt
```
What you'll see, in order:
1. Data split: 80% to learn from, 20% hidden to test on.
2. **MVO lines** ("MVO iter 7/15 ..."): the optimizer tries different feature combinations and keeps the best. Each line prints the score (lower = better) and how many features it kept.
3. The chosen features, the report card (accuracy, precision, recall), and "saved to model".

Takes about 1 minute. Then restart `python app.py` to use the new brain. Knobs: `--pop 20 --iters 30` searches harder (slower); `--trees 100` makes a bigger forest.

---

## Part 4: How the files connect (follow one click end-to-end)

1. You click **Analyze traffic**. JavaScript in `index.html` sends your text/file to `/api/analyze` (`fetch(...)`).
2. `app.py` receives it in the `analyze()` function and calls `parse_records()` from `ids_core.py` to turn text into a clean table. Bad input (missing values, wrong column count) returns a clear error message instead of crashing.
3. `model.predict(...)` (the brain loaded from `ids_model.joblib`) cleans the numbers the same way as in training, keeps only the 15 chosen features, and returns a verdict plus an attack probability for each row.
4. `app.py` sends the summary back as JSON. `index.html` draws tiles, bars and the table.
5. When you click a row, the page calls `/api/explain`. The model replaces each feature, one at a time, with its *average* value and measures how much the attack chance drops. Big drops = important reasons.

Where would you change things?
- Change the look → `frontend/index.html` (the `<style>` section).
- Add an endpoint → `backend/app.py`.
- Change what's learned → `backend/train.py`, then re-train.

---

## Part 5: Put it on the internet (free, using Render)

You'll copy the project to **GitHub** (online storage for code), then tell **Render** (a hosting company) to run it.

**A. Upload to GitHub**
1. Create a free account at https://github.com .
2. Click **+** → **New repository**. Name it `traffic-inspector`, leave it Public, **don't** tick "Add a README", click **Create repository**.
3. In a terminal opened in the **`ids-project`** folder (not `backend`):
   ```
   git init
   git add .
   git commit -m "first version"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/traffic-inspector.git
   git push -u origin main
   ```
   (Replace `YOUR-USERNAME`. If asked to log in, follow the prompt. GitHub may ask for a "personal access token" instead of a password; its page walks you through making one.)
   Check the repo page: you should see `backend`, `frontend`, `render.yaml`.

**B. Deploy on Render**
1. Sign up free at https://render.com (use "Sign in with GitHub").
2. Click **New +** → **Blueprint** → connect your `traffic-inspector` repo → **Apply**. Render reads `render.yaml` and fills in everything.
   *(Prefer manual? New + → Web Service → pick repo → Build command: `pip install -r backend/requirements.txt` → Start command: `cd backend && gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --timeout 120` → add environment variable `PYTHON_VERSION` = `3.12.3` → Free plan → Create.)*
3. Wait 3-6 minutes, watching the **Logs**. When it says "Your service is live", click the URL at the top (like `https://traffic-inspector-ids.onrender.com`).
4. Share that link. 🎉

**Things to know about the free plan**
- The app *sleeps after ~15 minutes of no visitors*; the first visit afterwards takes ~30-60 s to wake up. Normal.
- To update later: change files → `git add .` → `git commit -m "update"` → `git push`. Render redeploys by itself.
- Never upload private data. Anything you analyze goes to that server.

---

## Part 6: Troubleshooting

| Problem | Fix |
|---|---|
| `'python' is not recognized` | Reinstall Python with "Add to PATH" ticked; or try `py` or `python3` instead. |
| `No module named flask` | Your `(venv)` isn't on. Re-run the activate command (step 5), then `pip install -r requirements.txt`. |
| Page says "Could not load examples" | The server isn't running, or you opened the HTML file directly. Always use http://localhost:5000. |
| "Address already in use" | Another program uses port 5000. Run `PORT=5001 python app.py` (Mac/Linux) or `set PORT=5001` then `python app.py` (Windows) and open :5001. |
| "Row 1 has a missing or non-numeric value" | Your CSV columns are in the wrong order or a field is blank. Rows must follow the KDD order: duration, protocol_type, service, flag, src_bytes, ... |
| Render build fails | Open the Logs; usually a typo in the start command or the repo root is wrong (`render.yaml` must be at the top level). |

---

## Part 7: Honest limits (please read)

- **"No flaws" doesn't exist for an IDS.** What I did: tested every endpoint and bad-input case, fixed bugs found, and avoided data leakage (normalization is fitted on training data only).
- **The ~99.5% score is flattering.** It comes from a random 80/20 split of NSL-KDD, where near-duplicate attacks land in both halves. The paper's 99.19% has the same issue. On the official separate test file (KDDTest+) or live traffic, expect far lower, often 75-85% for models like this. Rare classes are weak too (U2R has only ~50 examples in the whole dataset).
- **Old data.** NSL-KDD is from 1999-era traffic. It teaches the idea well but will not catch modern attacks.
- **The app doesn't sniff live traffic.** It analyzes records you give it, already converted into KDD's 41 features. Capturing and converting real packets is a separate project (e.g. with Zeek/CICFlowMeter, and a model trained on matching features).
- **Deviation from the paper:** the app's classifier is a Random Forest, not CNN-BiGRU-AM, because the build environment had no deep-learning library. `train_deep_colab.py` has the paper's architecture, but it is **untested** by me. ALO tuning is not implemented. Explanations use occlusion rather than the `shap` library; to use real SHAP you can `pip install shap` and extend `IDSModel.explain`.
