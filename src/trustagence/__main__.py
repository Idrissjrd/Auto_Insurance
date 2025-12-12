"""
Final launcher for the Vehicle Insurance Streamlit Dashboard
------------------------------------------------------------
This file serves as the single entry point for the full Streamlit app.

To launch the dashboard, run:

    streamlit run src/main.py
"""

import sys
from streamlit.web import cli as stcli
from pathlib import Path


def cli():
    """Point d'entrée appelé par 'uv run trustagence'."""

    # Trouver automatiquement main_dashboard.py dans le même dossier
    dashboard = Path(__file__).with_name("main_dashboard.py")

    # Préparer un faux appel en ligne de commande :
    # équivalent exact de : streamlit run src/trustagence/main_dashboard.py
    sys.argv = ["streamlit", "run", str(dashboard)]

    # Lancer Streamlit
    stcli.main()


if __name__ == "__main__":
    cli()
