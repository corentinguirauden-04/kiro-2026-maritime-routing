# Utilisation ponctuelle d'un PC des salles informatiques de l'X (SSH)

Guide pratique pour déporter ponctuellement un calcul lourd sur 1 ou 2 postes Linux des salles informatiques (salles 30 à 36) de l'École polytechnique via OpenSSH natif sous Windows, tout en restant respectueux des autres utilisateurs.

---

## 1. Configuration SSH unique (grâce au `$HOME` NFS partagé)

Tous les postes des salles 30 à 36 partagent le même répertoire personnel (`~`) monté en NFS : installer votre clé SSH et le dépôt **une seule fois** sur une machine rend la configuration disponible sur toutes les autres.

### Étape A — Vérifier l'accès « compte salle info »
Vérifier sur `https://annuaire.polytechnique.fr` qu'une date d'expiration est bien renseignée pour le champ **compte salle info**.

### Étape B — Créer une clé SSH et la copier une fois
Depuis PowerShell (OpenSSH est intégré à Windows) :

```powershell
# 1. Créer une clé SSH (si vous n'en avez pas déjà dans ~\.ssh\id_ed25519)
ssh-keygen -t ed25519 -C "kiro_x"

# 2. Copier la clé publique sur un poste au hasard (ex. renault.polytechnique.fr)
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh prenom.nom@renault.polytechnique.fr "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
```

### Étape C — Configurer `~/.ssh/config` (facultatif mais très confortable)
Créer ou éditer `C:\Users\<vous>\.ssh\config` :

```sshconfig
Host *.polytechnique.fr
    User prenom.nom
    IdentityFile ~/.ssh/id_ed25519
    GSSAPIAuthentication no
    ServerAliveInterval 30
    ServerAliveCountMax 4
```

Une fois ce fichier en place, vous n'avez plus besoin de passer `--user prenom.nom` à `scripts/ssh_x.py` (vous pouvez aussi définir `$env:X_SSH_USER = "prenom.nom"`).

---

## 2. Utilisation avec `scripts/ssh_x.py`

### Trouver un poste libre (sans mobiliser ni scanner tout le parc)
Sonde uniquement un petit échantillon aléatoire (8 postes par défaut, plafonné à 15) et privilégie les postes avec **0 utilisateur connecté** et une charge CPU faible :

```powershell
python scripts/ssh_x.py find --sample 8 --count 3
# Ou dans une salle précise (30 à 36) :
python scripts/ssh_x.py find --room 36 --sample 6 --count 3
```

### Initialiser le code minimal et l'environnement virtuel sur le NFS (une seule fois)

```powershell
python scripts/ssh_x.py setup --host renault
```

Le script envoie **uniquement le strict nécessaire** sur le NFS (`src/`, `scripts/`, `requirements.txt` — sans `docs/`, `tests/`, `.git` ni aucun identifiant GitHub, ce qui fonctionne directement même avec un dépôt GitHub privé), crée un environnement virtuel isolé `.venv` sur Python 3.13 (`/usr/local/Anaconda3-2025.*`, sans cache pip), installe `requirements.txt`, puis lance `scripts/check_env.py`.

### Envoyer `data/` et lancer un calcul ponctuel (avec `nice -n 10`)

```powershell
# Envoie data/ une fois vers ~/Kiro_2026/data/ (partagé sur tout le NFS)
python scripts/ssh_x.py sync --host renault --push-only

# Lance un solveur sur un poste libre, puis rapatrie et fusionne prudemment best_solutions/
python scripts/ssh_x.py run --host renault --solver alns --filter large --time-limit 300 --workers 4
```

### Rapatrier et fusionner manuellement les records distants

```powershell
python scripts/ssh_x.py sync --host renault --pull-only
```

---

## 3. Règles de bon usage et points techniques importants

- **Usage mesuré et courtois :** ne lancer des calculs que sur 1 ou quelques postes réellement nécessaires, **jamais** sur l'ensemble du parc. Choisir des machines sans utilisateur connecté (`USERS = 0`) et conserver `nice -n 10`.
- **Horaires et nettoyage automatique DSI :** en semaine pendant les heures de cours (8h–18h), la DSI peut interrompre les tâches sans présence physique ; les soirées (18h–8h) et week-ends sont les créneaux privilégiés.
- **Écritures concurrentes sur NFS :** comme `~/Kiro_2026/best_solutions/` est partagé sur NFS, si vous utilisez 2 postes simultanément, attribuez-leur des instances **disjointes** via `--filter` (ex. `--filter large` sur un poste et `--filter huge` sur un autre).
- **Licence Gurobi sur les PC Linux de l'X :** une licence Gurobi *Regular* liée à votre PC portable Windows ne fonctionne pas sur les postes Linux de l'X. Sur ces machines :
  - privilégier **ALNS**, **Recuit Simulé**, **Numba** ou **OR-Tools CP-SAT** (aucune licence requise) ;
  - ou activer une licence académique **Gurobi WLS** (Web License Service, utilisable sur n'importe quelle machine Linux) ;
  - ou vérifier les jetons disponibles sur `http://jetons.polytechnique.fr`.
- **Ne pas stocker de gros fichiers temporaires dans `~` :** si nécessaire, utiliser `/tmp` pour des fichiers jetables (jamais de données critiques dans `/Data` ou `/tmp`, qui peuvent être nettoyés).
