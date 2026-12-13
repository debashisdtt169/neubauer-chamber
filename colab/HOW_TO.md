# Neubauer Chamber Practical in Google Colab

1. Go to colab.research.google.com → **File → Upload notebook** → pick `Neubauer_Chamber_Practical.ipynb`.
   (Or paste `neubauer_practical.py` into one cell.)
2. **Runtime → Run all.** It takes under a minute.
3. The last cell downloads 4 files. If Chrome asks "Allow multiple downloads?", click Allow:
   - `Neubauer_Chamber_Mac.zip` → double-click → drag **Neubauer Chamber.app** to Applications.
     First open: System Settings → Privacy & Security → **Open Anyway**.
   - `neubauer_chamber_app.html`: the animated lesson; open it on a phone or any browser, works offline.
   - `neubauer_observations.csv`: the 8-patient observation table.
   - `neubauer_results.png`: the counting-error graph, for the record book.

Editing: change `practical_template.py` (or `../index.html`), then run `python3 build.py`.
