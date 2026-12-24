from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
root=Path(__file__).resolve().parents[1]
out=root/'data/source/copper-v1.zip'
out.parent.mkdir(exist_ok=True,parents=True)
if not out.exists():
    with ZipFile(out,'x',compression=ZIP_DEFLATED) as z:
        for name,rows in json.loads((root/'annotations/copper-seed.json').read_text()).items():
            z.writestr('seed/'+name,''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
print(out)
