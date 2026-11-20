# (c) 2026 Claudio Ricci, University of Bologna. All rights reserved. See LICENSE.
import openpyxl, sys, csv
f, out = sys.argv[1], sys.argv[2]
wb=openpyxl.load_workbook(f,read_only=True)
ws=max(wb.worksheets,key=lambda w:w.max_row or 0)
rows=ws.iter_rows(values_only=True); h=next(rows)
keep=[r for r in rows if r[h.index('IndicatorsetNaam')] and 'ancrea' in str(r[h.index('IndicatorsetNaam')])+str(r[h.index('IndicatorsetCode')]) or (r[h.index('IndicatorsetNaam')] and 'alvlees' in str(r[h.index('IndicatorsetNaam')]).lower())]
with open(out,'w',newline='') as fh:
    w=csv.writer(fh); w.writerow(h); w.writerows(keep)
print(len(keep))
