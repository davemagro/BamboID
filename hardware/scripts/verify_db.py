"""Quick sanity check on species_seed.db."""
import io, sqlite3, sys, numpy as np
from pathlib import Path

db_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("species_seed.db")
conn = sqlite3.connect(str(db_path))
conn.row_factory = sqlite3.Row

rows = conn.execute("SELECT id, scientific_name, common_name FROM species ORDER BY id").fetchall()
print(f"Species in DB: {len(rows)}\n")
for r in rows:
    print(f"  [{r['id']:2d}] {r['scientific_name']}  /  {r['common_name']}")

protos = conn.execute("SELECT species_id, embedding FROM prototypes").fetchall()
print(f"\nPrototypes: {len(protos)}")
total = 0
for p in protos:
    arr = np.load(io.BytesIO(p["embedding"]))
    sci = conn.execute("SELECT scientific_name FROM species WHERE id=?", (p["species_id"],)).fetchone()[0]
    norm = float(np.linalg.norm(arr[0]))
    print(f"  [{p['species_id']:2d}] shape={arr.shape}  norm[0]={norm:.4f}  {sci}")
    total += arr.shape[0]

print(f"\nTotal support embeddings: {total}")
print(f"DB size: {db_path.stat().st_size // 1024} KB")
conn.close()
