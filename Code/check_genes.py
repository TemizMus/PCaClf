import pandas as pd

try:
    df = pd.read_csv('GDS2547.txt', sep=',', encoding='utf-8', on_bad_lines='skip', index_col=0)
except Exception:
    df = pd.read_csv('GDS2547.txt', sep=',', encoding='latin-1', on_bad_lines='skip', index_col=0)

print(f"Boyut: {df.shape}")
print()

targets = ['LINC00665','SMTN','RBPMS2','SELM','KANK2','CFL2','TRAF3IP2','SYNPO2',
           'AI126798','RRAS','ECHDC1 (#1)','BOC (#1)','INMT','LIX1L','CALM1','ARFGEF3']

print("=== Sutun Kontrolu ===")
found = []
not_found = []
for t in targets:
    if t in df.columns:
        print(f"  OK : {t}")
        found.append(t)
    else:
        base = t.split('(')[0].split(' ')[0].strip()
        fuzzy = [c for c in df.columns if base in c]
        print(f"  YOK: {t}  -> Benzer: {fuzzy[:5]}")
        not_found.append(t)

print()
print(f"Bulunan  ({len(found)}): {found}")
print(f"Bulunmayan ({len(not_found)}): {not_found}")
