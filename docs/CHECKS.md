# Final checks

- RMS recomputed from raw log M2 T1 seed 0: 0.3502 vs results.csv 0.3502: PASS
- RMS recomputed from raw log M1 T2 seed 0: 16.0574 vs results.csv 16.0574: PASS
- RMS recomputed from raw log M3 T3 seed 0: 12.1258 vs results.csv 12.1258: PASS
- Abstract and Conclusion numbers found in Table 5.1 or timing: PASS 
- Parameter table contains config values: PASS
- Holding torques 29.43 and 39.24 N m below tau_max 100: PASS
- No em or en dashes in document.xml: PASS
- All skeleton headings present: PASS []
- Equations (OMML) 14, figures 10, tables 5: PASS
- Each RQ opens with a bold one-sentence answer: PASS
- PDF built: 12 pages, no em or en dashes in PDF text: PASS
- report.md has equations, tables and figures (14 eq, 5 tables, 10 figures), no dashes: PASS
- Rerun ('M1', 'T1', 2, 0): 17.5521 vs stored 17.5521: PASS
- Rerun ('M2', 'T2', 1, 20000): 1.0722 vs stored 1.0722: PASS
- Rerun ('M3', 'T1', 2, 20000): 0.4313 vs stored 0.4313: PASS
- Retrained models n=5000 seed 0: inverse val RMS 2.4416 vs 2.4416; ensemble 20 step q error 3.8489 vs 3.8489: PASS
