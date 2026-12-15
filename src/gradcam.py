"""Save the Grad-CAM from a /predict response as a PNG in ./image.

Usage:
  .venv/bin/python src/gradcam.py photo.jpg             # calls /predict, saves the overlay + JSON
  .venv/bin/python src/gradcam.py photo.jpg stage1      # mode: full (default) | stage1 | stage2
  .venv/bin/python src/gradcam.py response.json     # decodes a response you already saved
  pbpaste | .venv/bin/python src/gradcam.py -          # decodes a response from stdin

Env: CORE_URL (default http://localhost:8000); AI_SERVICE_API_KEY is read from .env.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "image"


def predict(image: Path, mode: str = "full") -> dict:
    load_dotenv(ROOT / ".env")
    url = os.getenv("CORE_URL", "http://localhost:8000") + f"/predict?mode={mode}"
    boundary = uuid.uuid4().hex
    ctype = mimetypes.guess_type(image.name)[0] or "image/jpeg"
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{image.name}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + image.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if key := os.getenv("AI_SERVICE_API_KEY"):
        headers["x-api-key"] = key
    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers)) as r:
        return json.load(r)


def main() -> None:
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in ("full", "stage1", "stage2")):
        sys.exit(__doc__)
    arg = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) == 3 else "full"
    if arg == "-":
        response, stem = json.load(sys.stdin), "response"
    elif arg.lower().endswith(".json"):
        response, stem = json.loads(Path(arg).read_text()), Path(arg).stem
    else:
        response, stem = predict(Path(arg), mode), Path(arg).stem

    b64 = response.get("grad_cam_png_base64")
    stage2 = response.get("stage2") or {}
    if not b64 and not stage2.get("grad_cam_png_base64"):
        sys.exit("No Grad-CAM in the response (was it called with ?grad_cam=false?)")

    OUT_DIR.mkdir(exist_ok=True)
    tag = response.get("grad_cam_class") or response.get("mode", "X")
    name = f"{stem}_gradcam_{tag}_{time.strftime('%Y%m%d-%H%M%S')}"
    meta = {k: v for k, v in response.items() if k != "grad_cam_png_base64"}
    if b64:
        png = OUT_DIR / f"{name}.png"
        png.write_bytes(base64.b64decode(b64))
        print(f"saved {png.relative_to(ROOT)}")
    if b64_2 := stage2.get("grad_cam_png_base64"):
        png2 = OUT_DIR / f"{name}_stage2_L{stage2.get('level')}.png"
        png2.write_bytes(base64.b64decode(b64_2))
        meta["stage2"] = {k: v for k, v in stage2.items() if k != "grad_cam_png_base64"}
        print(f"saved {png2.relative_to(ROOT)}")
    (OUT_DIR / f"{name}.json").write_text(json.dumps(meta, indent=2))

    s = meta.get("stage1") or {}
    if s:
        print(f"class={meta.get('grad_cam_class')} status={s.get('status')} detected={s.get('detected')} dr_probability={s.get('dr_probability')}")
    if stage2:
        print(f"stage2 level={stage2.get('level')} ({stage2.get('label')}) confidence={stage2.get('confidence')}")
    elif err := response.get("stage2_error"):
        print(f"stage2 unavailable: {err}")


if __name__ == "__main__":
    main()
