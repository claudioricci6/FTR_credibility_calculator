"""Extract pancreatic resections from Texas Inpatient PUDF (tab-delimited zips).
Selection: any ICD-10-PCS procedure 0FBG0ZZ/0FBG4ZZ (excision of pancreas, open/laparoscopic)
or 0FTG0ZZ/0FTG4ZZ (resection of pancreas, open/laparoscopic). Diagnostic excisions (qualifier X) excluded.
Keeps all diagnosis/POA/procedure fields of base1 plus ICU/CCU charges from base2."""
import zipfile, glob, os, sys, csv, re
SRC = os.path.dirname(os.path.abspath(__file__)) + '/../File texas'
OUTDIR = os.path.dirname(os.path.abspath(__file__)) + '/per_quarter'
os.makedirs(OUTDIR, exist_ok=True)
PANC = {'0FBG0ZZ', '0FBG4ZZ', '0FTG0ZZ', '0FTG4ZZ'}
files = [SRC + '/' + a for a in sys.argv[1:]] if len(sys.argv) > 1 else sorted(glob.glob(SRC + '/*.zip'))
n_tot = 0
if True:
    for zf in files:
        fo = open(OUTDIR + '/' + os.path.basename(zf).replace('.zip', '.tsv'), 'w', newline=''); writer = None
        z = zipfile.ZipFile(zf)
        b1 = [n for n in z.namelist() if 'base1' in n.lower()][0]
        b2 = [n for n in z.namelist() if 'base2' in n.lower()][0]
        keep, rows = set(), []
        with z.open(b1) as fh:
            hdr = fh.readline().decode('latin1').rstrip('\r\n').split('\t')
            pidx = [i for i, h in enumerate(hdr) if h == 'PRINC_SURG_PROC_CODE' or h.startswith('OTH_SURG_PROC_CODE_')]
            for line in fh:
                r = line.decode('latin1').rstrip('\r\n').split('\t')
                if any(r[i] in PANC for i in pidx if i < len(r)):
                    rows.append(r); keep.add(r[0])
        icu = {}
        with z.open(b2) as fh:
            h2 = fh.readline().decode('latin1').rstrip('\r\n').split('\t')
            ii, ci = h2.index('ICU_AMOUNT'), h2.index('CCU_AMOUNT')
            for line in fh:
                r = line.decode('latin1').rstrip('\r\n').split('\t')
                if r[0] in keep: icu[r[0]] = (r[ii], r[ci])
        w = csv.writer(fo, delimiter='\t')
        if writer is None:
            w.writerow(hdr + ['ICU_AMOUNT', 'CCU_AMOUNT', 'SOURCE_FILE']); writer = w
        for r in rows:
            r = (r + [''] * len(hdr))[:len(hdr)]
            w.writerow(r + list(icu.get(r[0], ('', ''))) + [os.path.basename(zf)])
        fo.close(); n_tot += len(rows)
        print(os.path.basename(zf), len(rows), flush=True)
print('TOTAL', n_tot)
