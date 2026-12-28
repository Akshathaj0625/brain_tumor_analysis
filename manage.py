"""Admin tasks:  python manage.py create-admin you@example.com "Your Name"
                python manage.py promote you@example.com
                python manage.py sync-once"""
import getpass
import sys

from werkzeug.security import generate_password_hash

from config import default_config
from db import Database


def main(argv):
    cfg = default_config()
    cfg["DATA_DIR"].mkdir(parents=True, exist_ok=True)
    db = Database(cfg["DB_PATH"])
    if len(argv) >= 3 and argv[1] == "create-admin":
        email, name = argv[2].lower(), (argv[3] if len(argv) > 3 else "Admin")
        pw = getpass.getpass("Password (min 8 chars): ")
        if len(pw) < 8:
            sys.exit("Password too short.")
        db.create_user(name, email, generate_password_hash(pw), "admin")
        print("Admin created:", email)
    elif len(argv) == 3 and argv[1] == "promote":
        print("Promoted." if db.set_role(argv[2].lower(), "admin") else "No such user.")
    elif argv[1:2] == ["sync-once"]:
        from sync import make_backend, sync_pending
        print(sync_pending(db, make_backend(cfg["SYNC_BACKEND"], cfg["DATA_DIR"])))
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv)
