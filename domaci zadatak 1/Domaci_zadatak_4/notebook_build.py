import fitz,json,io,contextlib,base64,os
from pathlib import Path
os.environ["LOKY_MAX_CPU_COUNT"]="2"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
cells=[]
env={'__file__':'02_Kod/domaci4.py'}
def show():
    b=io.BytesIO()
    plt.savefig(b,format="png",bbox_inches="tight")
    out.append(dict(output_type="display_data",metadata={},data={"image/png":base64.b64encode(b.getvalue()).decode()}))
plt.show=show
for n,part in enumerate(Path("02_Kod/domaci4.py").read_text("utf-8-sig").split("# %% ")[1:],1):
    title,code=part.split("\n",1)
    cells.append(dict(cell_type="markdown",metadata={},source="## "+title))
    out=[]
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        exec(code,env)
    if buf.getvalue(): out.insert(0,dict(output_type="stream",name="stdout",text=buf.getvalue()))
    cells.append(dict(cell_type="code",metadata={},source=code,outputs=out,execution_count=n))
Path("02_Kod/domaci4.ipynb").write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata=dict(kernelspec=dict(name="python3",display_name="Python 3",language="python")),cells=cells),ensure_ascii=False),encoding="utf8")

