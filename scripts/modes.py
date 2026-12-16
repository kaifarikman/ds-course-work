"""Six training variants of the assignment: names, report labels, colours and markers shared by figures and tables."""

MODES = ["base", "real", "synthetic_small", "combined_small", "synthetic", "combined"]

# variant number in the assignment template (delivery/latex/template.tex)
NUMBER = {"base": 1, "real": 2, "synthetic_small": 3, "combined_small": 4, "synthetic": 5, "combined": 6}

LABEL = {
    "base": "Без обогащения",
    "real": "Ручное",
    "synthetic_small": "Искусственное, объём ручного",
    "combined_small": "Совместное, объём ручного",
    "synthetic": "Искусственное, полный объём",
    "combined": "Полный набор",
}

SHORT = {
    "base": "1 база",
    "real": "2 ручн.",
    "synthetic_small": "3 иск. мал.",
    "combined_small": "4 совм. мал.",
    "synthetic": "5 иск. полн.",
    "combined": "6 полный",
}

# Okabe–Ito palette: distinguishable for colour-blind readers and in greyscale together with markers
COLOR = {"base": "#4D4D4D", "real": "#E69F00", "synthetic_small": "#56B4E9",
         "combined_small": "#CC79A7", "synthetic": "#0072B2", "combined": "#D55E00"}
MARKER = {"base": "o", "real": "s", "synthetic_small": "^", "combined_small": "v", "synthetic": "D", "combined": "P"}
