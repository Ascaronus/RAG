"""Password hash generator for RAG_WEB_USERS.

Usage: ``python -m rag.web.tools <password>``
Prints a ``pbkdf2_sha256$...`` hash to paste into the RAG_WEB_USERS JSON.
The hash never appears in git, logs or the panel itself.
"""
import sys

from rag.web.auth import hash_password


def main():
    if len(sys.argv) != 2:
        print("usage: python -m rag.web.tools <password>", file=sys.stderr)
        raise SystemExit(2)
    print(hash_password(sys.argv[1]))


if __name__ == "__main__":
    main()