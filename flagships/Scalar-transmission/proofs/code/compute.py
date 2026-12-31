"""Table writer extracted from the research collection."""
import csv
from pathlib import Path
DIR=Path(__file__).resolve().parents[1]/"data"
DIR.mkdir(parents=True,exist_ok=True)

def save(name,rows):
    with (DIR/(name+'.csv')).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    print(name,len(rows),flush=True)
