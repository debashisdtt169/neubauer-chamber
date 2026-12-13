"""Build neubauer_practical.py + Neubauer_Chamber_Practical.ipynb from the template.
Embeds ../index.html (gzip+base64) so the Colab code needs no other files.
Run after editing practical_template.py or ../index.html:  python3 build.py"""
import base64, gzip, os, re, textwrap
import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
html = open(os.path.join(HERE, "..", "index.html"), "rb").read()
b64 = base64.b64encode(gzip.compress(html, 9)).decode()
blob = 'APP_B64 = """\n' + "\n".join(textwrap.wrap(b64, 100)) + '\n"""\n'

src = open(os.path.join(HERE, "practical_template.py"), encoding="utf-8").read()
marker = "APP_HTML = gzip.decompress"
assert src.count(marker) == 1
src = src.replace(marker, blob + marker)
src = src.replace("base64.b64decode(APP_B64)", 'base64.b64decode(APP_B64.replace("\\n", ""))')
open(os.path.join(HERE, "neubauer_practical.py"), "w", encoding="utf-8").write(src)

cells = []
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    head, _, body = chunk.partition("\n")
    if head.strip().startswith("[markdown]"):
        md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
        cells.append(nbformat.v4.new_markdown_cell(md))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "colab": {"name": "Neubauer_Chamber_Practical.ipynb"}})
nbformat.write(nb, os.path.join(HERE, "Neubauer_Chamber_Practical.ipynb"))
print(f"built: {len(cells)} cells, app blob {len(b64)/1024:.0f} KB")
