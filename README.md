## Datasets da https://archive.ics.uci.edu/, le caratteristiche per ora sono:
- dataset solo numerici
- dataset con poche features: il numero di feature poi lo usiamo anche per ordinare i risultati
- dataset per clasificazione binaria

## Per la conversione da numeri a stringhe:
- portiamo tutti i numeri tra zero e uno normalizzando
- se ci sono numeri negativi la codifica è la seguente: -10 diventa [0 000010101] cioè bit che indica il segno (0, se negativo e 1 positivo) e concatenata la codifica del numero
  
## Esperimenti:
- metriche specifiche: numero di stati, numero di archi, numero di stringhe parsate dal modello (potrebbero esserci caratteri mai incontrati in learning e quindi alcune stringhe in test potrebbero essere non parsate, in quel caso non le usiamo e ci segniamo che quelle non le abbiamo classificate), profondità (lunghezza massima del cammino più breve da stato iniziale a qualsiasi stato)
- metriche standard: Balanced accuracy, F1, MCC
- altri parametri: 
