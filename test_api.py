"""Quick test of the /digitize endpoint."""
import json
import sys
import requests

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8001
image = sys.argv[2] if len(sys.argv) > 2 else "data/2.jpg"

resp = requests.post(
    f"http://127.0.0.1:{port}/digitize",
    files={"file": (image, open(image, "rb"), "image/jpeg")},
    timeout=600,
)
data = resp.json()
print(f"Status : {resp.status_code}")
print(f"Fields : {len(data.get('fields', []))}")

for f in data.get("fields", [])[:15]:
    kind = f.get("kind", "?")
    text = f.get("text", "")[:80]
    latex = f.get("latex", "")
    bbox = f.get("bbox", [])
    conf = f.get("confidence", 0)
    row = f.get("row", "?")
    print(f"  [{kind:<8}] row={row}  conf={conf:.4f}  text={text!r}")
    if latex:
        print(f"             latex={latex!r}")

print(f"\nViolations : {len(data.get('violations', []))}")
print(f"Hypotheses : {len(data.get('hypotheses', []))}")
print(f"Recovery   : {len(data.get('recovery_actions', []))}")
print(f"Review     : {data.get('review', {}).get('accepted', '?')}")

# Save full output
out = "outputs/api_test_result.json"
with open(out, "w", encoding="utf-8") as fp:
    json.dump(data, fp, indent=2, default=str)
print(f"\nFull JSON saved to: {out}")
