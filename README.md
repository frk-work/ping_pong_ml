# PingPong RL Project

**Abstract:** Progetto di Machine Learning in cui ho addestrato un braccio robotico a giocare a ping-pong in un ambiente virtuale, utilizzando algoritmi di Reinforcement Learning (DDPG) per apprendere strategie di gioco complesse in uno spazio di azioni continuo.

**Report:** `ML_DEF/ReportML2.pdf` (dettagli completi).

**Nota:** i modelli e i log non sono inclusi qui per dimensione e privacy.

**Struttura principale**
- `ML_DEF/` : codice sorgente e script principali (server, client, training, test, ambienti)
- `ML_DEF/models/` : modelli salvati (non inclusi nel repo per default)
- `ML_DEF/runs/` : directory di TensorBoard / log (ignorata nel repo)

**Setup rapido (Windows / PowerShell)**

- Requisiti: Python 3.8+, `git`.
- Consiglio di lavorare dentro la cartella `ML_DEF` perché gli script si aspettano quel CWD.

**Avviare server, client e training**

Nota: esegui i comandi dentro `ML_DEF/` (o usa il percorso `ML_DEF/script.py`).

- Avvia il server di simulazione (GUI o headless). Per opzioni usa `--help`:
```powershell
cd ML_DEF
python server.py --help
python server.py
```

- Avvia un client di test che carica i modelli in `models/`:
```powershell
python test.py --client_name TEST_AI --client_host localhost --client_port 9543
```

- Per addestrare un agente:
```powershell
python train.py --client_name AI --save_dir ./models/ --timesteps 240000
```

**Nota su modelli e log**
- `ML_DEF/models/` e `ML_DEF/runs/` sono esclusi dal repo per dimensione e privacy. Per condividere modelli grandi caricali su storage esterno (Google Drive, Zenodo) o usa Git LFS.

**Risoluzione problemi comuni**
- Porta: il server usa per default `9543`. Verifica che la porta sia libera.
- Dipendenze: se mancano pacchetti, installali con `pip install <package>`.
- File >100MB: GitHub blocca file singoli >100MB senza LFS.