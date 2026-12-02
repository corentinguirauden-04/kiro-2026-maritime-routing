"""Utilitaire SSH léger pour exécuter ponctuellement des calculs sur un PC de l'X.

Conçu pour un usage raisonné et respectueux des salles informatiques (salles 30 à 36) :
- sonde uniquement un petit échantillon aléatoire (``--sample``, plafonné à 15) pour
  trouver un poste libre (0 utilisateur connecté, charge CPU faible) ;
- lance toujours les calculs avec ``nice -n 10`` pour ne jamais gêner un utilisateur ;
- tire parti du ``$HOME`` NFS partagé (une seule installation suffit pour toutes les machines) ;
- fusionne les résultats rapatriés via ``scripts/merge_solutions.py`` sans jamais
  écraser un meilleur record local.
"""

import argparse
import io
import os
import random
import shlex
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

# Permet l'exécution directe via `python scripts/ssh_x.py` sans régler PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DOMAIN = "polytechnique.fr"
DEFAULT_REMOTE_DIR = "~/Kiro_2026"
MAX_SAMPLE_HOSTS = 15
# Seuls les fichiers nécessaires à l'exécution sont envoyés sur le NFS (rien de superflu).
REMOTE_SYNC_PATHS = ("src", "scripts", "requirements.txt")

# Catalogue des salles informatiques 30 à 36 (noms courts complétés par .polytechnique.fr).
ROOMS: dict[int, tuple[str, ...]] = {
    30: (
        "allemagne", "angleterre", "autriche", "belgique", "espagne", "finlande",
        "france", "groenland", "hollande", "hongrie", "irlande", "islande",
        "lituanie", "malte", "monaco", "pologne", "portugal", "roumanie", "suede",
    ),
    31: (
        "albatros", "autruche", "bengali", "coucou", "dindon", "epervier", "faisan",
        "gelinotte", "hibou", "harpie", "jabiru", "kamiche", "linotte", "loriol",
        "mouette", "nandou", "ombrette", "perdrix", "quetzal", "quiscale",
        "rouloul", "sitelle", "traquet", "urabu", "verdier",
    ),
    32: (
        "aerides", "barlia", "calanthe", "diuris", "encyclia", "epipactis",
        "gennaria", "habenaria", "isotria", "ipsea", "liparis", "lycaste",
        "malaxis", "neotinea", "oncidium", "ophrys", "orchis", "pleione",
        "pogonia", "serapias", "telipogon", "vanda", "vanilla", "xylobium", "zeuxine",
    ),
    33: (
        "ain", "allier", "ardennes", "carmor", "charente", "cher", "creuse",
        "dordogne", "doubs", "essonne", "finistere", "gironde", "indre", "jura",
        "landes", "loire", "manche", "marne", "mayenne", "morbihan", "moselle",
        "saone", "somme", "vendee", "vosges",
    ),
    34: (
        "ablette", "anchois", "anguille", "barbeau", "barbue", "baudroie",
        "brochet", "carrelet", "gardon", "gymnote", "labre", "lieu", "lotte",
        "mulet", "murene", "piranha", "raie", "requin", "rouget", "roussette",
        "saumon", "silure", "sole", "thon", "truite",
    ),
    35: (
        "acromion", "apophyse", "astragale", "atlas", "axis", "coccyx", "cote",
        "cubitus", "cuboide", "femur", "frontal", "humerus", "malleole",
        "metacarpe", "parietal", "perone", "phalange", "radius", "rotule",
        "sacrum", "sternum", "tarse", "temporal", "tibia", "xiphoide",
    ),
    36: (
        "bentley", "bugatti", "cadillac", "chrysler", "corvette", "ferrari",
        "fiat", "ford", "jaguar", "lada", "maserati", "mazda", "nissan", "niva",
        "peugeot", "pontiac", "porsche", "renault", "rolls", "rover", "royce",
        "simca", "skoda", "venturi", "volvo",
    ),
}


@dataclass(frozen=True)
class HostStatus:
    """État synthétique d'une machine distante sondée par SSH."""

    host: str
    reachable: bool
    users: int = 999
    load_1m: float = 999.0
    cpus: int = 1
    free_mem_gb: float = 0.0
    error: str = ""

    @property
    def load_ratio(self) -> float:
        """Charge normalisée par le nombre de cœurs (plus bas = plus disponible)."""
        return self.load_1m / max(self.cpus, 1)


def normalize_host(host: str) -> str:
    """Complète un nom court (ex. ``renault``) en FQDN ``renault.polytechnique.fr``."""
    return host if "." in host else f"{host}.{DOMAIN}"


def get_candidate_hosts(room: int | None = None) -> list[str]:
    """Retourne les FQDN disponibles pour une salle donnée ou l'ensemble des salles."""
    if room is not None:
        if room not in ROOMS:
            raise ValueError(f"Salle inconnue : {room} (attendu parmi {sorted(ROOMS)}).")
        return [f"{name}.{DOMAIN}" for name in ROOMS[room]]
    return [f"{name}.{DOMAIN}" for names in ROOMS.values() for name in names]


def parse_probe_output(host: str, raw_output: str) -> HostStatus:
    """Parse la ligne ``users|load_1m|cpus|free_mem_kb`` renvoyée par la sonde distante."""
    parts = raw_output.strip().split("|")
    if len(parts) != 4:
        return HostStatus(host=host, reachable=False, error=f"sortie inattendue: {raw_output!r}")
    try:
        users = int(parts[0])
        load_1m = float(parts[1])
        cpus = max(int(parts[2]), 1)
        free_mem_gb = float(parts[3]) / (1024.0 * 1024.0)
        return HostStatus(
            host=host,
            reachable=True,
            users=users,
            load_1m=load_1m,
            cpus=cpus,
            free_mem_gb=free_mem_gb,
        )
    except ValueError as exc:
        return HostStatus(host=host, reachable=False, error=str(exc))


def _ssh_target(user: str | None, host: str) -> str:
    """Construit la cible ``user@host`` (ou ``host`` si configuré dans ``~/.ssh/config``)."""
    fqdn = normalize_host(host)
    return f"{user}@{fqdn}" if user else fqdn


def _probe_host(host: str, user: str | None, timeout: int = 6) -> HostStatus:
    """Interroge rapidement une machine en mode non interactif (clé SSH requise)."""
    remote_cmd = (
        "echo \"$(who | wc -l)|$(cut -d' ' -f1 /proc/loadavg)"
        "|$(nproc)|$(awk '/MemAvailable/ {print $2}' /proc/meminfo)\""
    )
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "GSSAPIAuthentication=no",
        "-o", f"ConnectTimeout={timeout}",
        "-o", "StrictHostKeyChecking=accept-new",
        _ssh_target(user, host),
        remote_cmd,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 8)
        if res.returncode != 0:
            err = (res.stderr or res.stdout).strip().splitlines()[:1]
            return HostStatus(host=host, reachable=False, error=err[0] if err else "échec SSH")
        return parse_probe_output(host, res.stdout)
    except subprocess.TimeoutExpired:
        return HostStatus(host=host, reachable=False, error="timeout")


def cmd_find(args: argparse.Namespace) -> None:
    """Sonde un petit échantillon aléatoire et affiche les machines les plus libres."""
    candidates = get_candidate_hosts(args.room)
    sample_size = min(args.sample, MAX_SAMPLE_HOSTS, len(candidates))
    chosen = random.sample(candidates, sample_size)

    print(f"Sondage discret de {sample_size} poste(s)...")
    results: list[HostStatus] = []
    with ThreadPoolExecutor(max_workers=min(sample_size, 6)) as pool:
        futures = {pool.submit(_probe_host, h, args.user, args.timeout): h for h in chosen}
        for future in as_completed(futures):
            results.append(future.result())

    reachable = [r for r in results if r.reachable]
    # Priorité absolue : 0 utilisateur connecté, puis charge normalisée minimale.
    reachable.sort(key=lambda r: (r.users > 0, r.load_ratio, -r.free_mem_gb))

    print(f"\n{'HÔTE':<34} {'USERS':>5} {'LOAD/CPU':>10} {'CPUS':>5} {'RAM LIBRE':>10}")
    print("-" * 70)
    for st in reachable[: args.count]:
        print(
            f"{st.host:<34} {st.users:>5} {st.load_1m:>5.2f}/{st.cpus:<4} "
            f"{st.cpus:>5} {st.free_mem_gb:>8.1f} Go"
        )

    if not reachable:
        print("Aucun poste joignable en mode clé SSH (BatchMode).")
        print("Vérifiez votre clé SSH (~/.ssh/authorized_keys) ou utilisez docs/ssh_polytechnique.md.")
        failed = [r for r in results if not r.reachable][:3]
        for st in failed:
            print(f"  - {st.host}: {st.error}")


def _build_code_archive() -> bytes:
    """Empaquette uniquement le code nécessaire (src/, scripts/, requirements.txt) en tar.gz."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel_name in REMOTE_SYNC_PATHS:
            full_path = PROJECT_ROOT / rel_name
            if not full_path.exists():
                continue
            if full_path.is_file():
                tar.add(full_path, arcname=rel_name)
            else:
                for file_path in sorted(full_path.rglob("*")):
                    if file_path.is_dir():
                        continue
                    if "__pycache__" in file_path.parts or file_path.suffix == ".pyc":
                        continue
                    arcname = file_path.relative_to(PROJECT_ROOT).as_posix()
                    tar.add(file_path, arcname=arcname)
    return buf.getvalue()


def _push_code(target: str, remote_dir: str) -> None:
    """Envoie uniquement src/, scripts/ et requirements.txt vers le NFS (compatible dépôt privé)."""
    archive = _build_code_archive()
    remote_cmd = (
        f"mkdir -p {remote_dir}/data {remote_dir}/best_solutions && "
        f"rm -rf {remote_dir}/src {remote_dir}/scripts && "
        f"tar -xzf - -C {remote_dir}"
    )
    subprocess.run(
        [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "GSSAPIAuthentication=no",
            "-o", "StrictHostKeyChecking=accept-new",
            target,
            remote_cmd,
        ],
        input=archive,
        check=True,
    )


def cmd_setup(args: argparse.Namespace) -> None:
    """Envoie le code minimal sur le $HOME NFS et installe/met à jour le .venv (sans cache pip)."""
    target = _ssh_target(args.user, args.host)
    remote_dir = args.remote_dir
    print(f"Synchronisation du code minimal vers {target}:{remote_dir} (NFS partagé)...")
    _push_code(target, remote_dir)

    script = (
        f"set -e; "
        f"cd {remote_dir}; "
        f"PYTHON_BIN=''; "
        f"for cand in /usr/local/Anaconda3-2025.*/bin/python /usr/local/Anaconda3-2024.*/bin/python $(command -v python3.13 python3.12 python3.11 2>/dev/null) /usr/local/Anaconda3-*/bin/python $(command -v python3); do "
        f"  if [ -x \"$cand\" ]; then PYTHON_BIN=\"$cand\"; break; fi; "
        f"done; "
        f"echo \"Python distant : $PYTHON_BIN ($($PYTHON_BIN --version))\"; "
        f"if [ ! -d .venv ]; then $PYTHON_BIN -m venv .venv; fi; "
        f". .venv/bin/activate; "
        f"pip install --no-cache-dir --quiet -r requirements.txt; "
        f"python scripts/check_env.py"
    )
    print(f"Vérification de l'environnement virtuel sur {target}...")
    subprocess.run(
        [
            "ssh",
            "-n",
            "-o", "BatchMode=yes",
            "-o", "GSSAPIAuthentication=no",
            "-o", "StrictHostKeyChecking=accept-new",
            target,
            script,
        ],
        stdin=subprocess.DEVNULL,
        check=True,
    )


def _pull_and_merge_solutions(target: str, remote_dir: str, label: str) -> None:
    """Rapatrie ``best_solutions/`` depuis le poste distant et fusionne prudemment en local."""
    from scripts.merge_solutions import merge_directory
    from src.problem.adapter import build_adapter, list_instance_paths

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        res = subprocess.run(
            [
                "scp", "-q", "-r",
                "-o", "GSSAPIAuthentication=no",
                "-o", "StrictHostKeyChecking=accept-new",
                f"{target}:{remote_dir}/best_solutions/.",
                str(tmp_dir),
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(f"Avertissement : impossible de rapatrier best_solutions/ ({res.stderr.strip()})")
            return

        data_dir = Path("data")
        instance_paths = list_instance_paths(data_dir)
        if not instance_paths:
            print("Solutions distantes rapatriées, mais aucune instance locale dans data/ pour la fusion.")
            return

        adapter = build_adapter(data_dir)
        promoted, skipped, invalid = merge_directory(
            candidate_dir=tmp_dir,
            adapter=adapter,
            instance_paths=instance_paths,
            best_dir=Path("best_solutions"),
            source_label=label,
        )
        print(
            f"Fusion locale : {promoted} promue(s), {skipped} non améliorante(s), {invalid} invalide(s)."
        )


def cmd_sync(args: argparse.Namespace) -> None:
    """Synchronise le code minimal + ``data/`` vers le NFS et/ou rapatrie ``best_solutions/``."""
    target = _ssh_target(args.user, args.host)
    remote_dir = args.remote_dir

    if not args.pull_only:
        print(f"Envoi du code minimal (src/, scripts/) vers {target}:{remote_dir} ...")
        _push_code(target, remote_dir)
        local_data = Path("data")
        if local_data.exists() and any(local_data.iterdir()):
            print(f"Envoi de data/ vers {target}:{remote_dir}/data/ ...")
            subprocess.run(
                [
                    "scp", "-r",
                    "-o", "GSSAPIAuthentication=no",
                    "-o", "StrictHostKeyChecking=accept-new",
                    "data/.",
                    f"{target}:{remote_dir}/data/",
                ],
                check=True,
            )
        else:
            print("Dossier data/ local vide : aucun fichier de données envoyé.")

    if not args.push_only:
        print(f"Rapatriement et fusion de {target}:{remote_dir}/best_solutions/ ...")
        _pull_and_merge_solutions(target, remote_dir, label=f"ssh_{args.host.split('.')[0]}")


def cmd_run(args: argparse.Namespace) -> None:
    """Synchronise le code, exécute ``run_batch.py`` (``nice -n 10``) puis rapatrie les records."""
    target = _ssh_target(args.user, args.host)
    remote_dir = args.remote_dir

    print(f"Synchronisation du code minimal vers {target}:{remote_dir} ...")
    _push_code(target, remote_dir)

    if args.sync_data:
        local_data = Path("data")
        if local_data.exists() and any(local_data.iterdir()):
            subprocess.run(
                [
                    "scp", "-r",
                    "-o", "GSSAPIAuthentication=no",
                    "-o", "StrictHostKeyChecking=accept-new",
                    "data/.",
                    f"{target}:{remote_dir}/data/",
                ],
                check=True,
            )

    filter_arg = f" --filter {shlex.quote(args.filter)}" if args.filter else ""
    seed_arg = f" --seed {args.seed}" if args.seed is not None else ""
    remote_cmd = (
        f"cd {remote_dir} && "
        f". .venv/bin/activate && "
        f"nice -n 10 python scripts/run_batch.py "
        f"--solver {shlex.quote(args.solver)} "
        f"--time-limit {args.time_limit} "
        f"--workers {args.workers}{filter_arg}{seed_arg}"
    )
    print(f"Exécution sur {target} (nice -n 10, workers={args.workers}, budget={args.time_limit}s)...")
    try:
        subprocess.run(
            [
                "ssh",
                "-n",
                "-o", "BatchMode=yes",
                "-o", "GSSAPIAuthentication=no",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", "ServerAliveInterval=30",
                "-o", "ServerAliveCountMax=10",
                target,
                remote_cmd,
            ],
            stdin=subprocess.DEVNULL,
            check=True,
        )
    finally:
        if not args.no_pull:
            _pull_and_merge_solutions(
                target,
                remote_dir,
                label=f"{args.solver}@{args.host.split('.')[0]}",
            )


def main() -> None:
    """Point d'entrée CLI pour piloter ponctuellement un poste Linux de l'X."""
    default_user = os.environ.get("X_SSH_USER")
    parser = argparse.ArgumentParser(
        description="Assistant SSH léger pour utiliser ponctuellement un PC des salles infos de l'X."
    )
    parser.add_argument(
        "--user",
        default=default_user,
        help="Login prenom.nom (ou variable d'environnement X_SSH_USER / ~/.ssh/config).",
    )
    parser.add_argument(
        "--remote-dir",
        default=DEFAULT_REMOTE_DIR,
        help=f"Répertoire du dépôt sur le $HOME NFS (défaut : {DEFAULT_REMOTE_DIR}).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_find = sub.add_parser("find", help="Sonde quelques postes au hasard pour en trouver un libre.")
    p_find.add_argument("--room", type=int, default=None, help="Limiter à une salle (30 à 36).")
    p_find.add_argument("--sample", type=int, default=8, help="Nombre de postes sondés (max 15).")
    p_find.add_argument("--count", type=int, default=5, help="Nombre de postes affichés.")
    p_find.add_argument("--timeout", type=int, default=6, help="Timeout SSH en secondes.")
    p_find.set_defaults(func=cmd_find)

    p_setup = sub.add_parser("setup", help="Synchronise le code minimal et prépare .venv sur le NFS.")
    p_setup.add_argument("--host", required=True, help="Poste cible (ex. renault ou renault.polytechnique.fr).")
    p_setup.set_defaults(func=cmd_setup)

    p_sync = sub.add_parser("sync", help="Synchronise code + data/ vers le NFS et rapatrie best_solutions/.")
    p_sync.add_argument("--host", required=True, help="Poste cible.")
    p_sync.add_argument("--push-only", action="store_true", help="Envoyer code + data/ uniquement.")
    p_sync.add_argument("--pull-only", action="store_true", help="Rapatrier best_solutions/ uniquement.")
    p_sync.set_defaults(func=cmd_sync)

    p_run = sub.add_parser("run", help="Synchronise le code, lance run_batch.py (nice -n 10) puis rapatrie.")
    p_run.add_argument("--host", required=True, help="Poste cible.")
    p_run.add_argument("--solver", required=True, help="Module solveur dans src/solvers/.")
    p_run.add_argument("--time-limit", type=float, default=120.0, help="Budget temps par instance (s).")
    p_run.add_argument("--workers", type=int, default=4, help="Nombre de workers distants.")
    p_run.add_argument("--filter", type=str, default="", help="Filtre sur le nom des instances.")
    p_run.add_argument("--seed", type=int, default=None, help="Graine aléatoire transmise à run_batch.py.")
    p_run.add_argument("--sync-data", action="store_true", help="Envoie data/ avant de lancer.")
    p_run.add_argument("--no-pull", action="store_true", help="Ne pas rapatrier best_solutions/ à la fin.")
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
