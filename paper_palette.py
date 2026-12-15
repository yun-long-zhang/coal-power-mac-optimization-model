"""Shared colour palette for the main-text figures (Figs. 1-4).

Technology colours are fixed across all figures. The four hues were checked for colour-vision deficiency
(protanopia, deuteranopia, tritanopia; OKLab distance >= 8 for every pair) and for normal vision
(OKLab distance >= 15 for every pair). A lower co-firing or saving level of the same technology is drawn as a
light tint of its colour and is always paired with a second cue (axis label, marker shape or line style).
"""

TECH = {
    "EC": "#1F5FA0",  # energy conservation: blue
    "DB": "#E8A33D",  # direct biomass co-firing: amber
    "GB": "#2CA58D",  # gasified biomass co-firing: green
    "CC": "#D1603D",  # carbon capture: vermilion
}
BC = TECH["DB"]  # biomass co-firing in general
RRH = "#8C8C8C"  # reference: retirement and replacement (neutral grey)
INK = "#1A1A1A"  # baseline curves, text
MUTED = "#4D4D4D"  # annotations
GRID = "#BDBDBD"


def tint(hex_color: str, f: float = 0.3) -> str:
    """Mix a colour with white (f = share of white)."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(round(c + (255 - c) * f) for c in (r, g, b))


def shade(hex_color: str, f: float = 0.3) -> str:
    """Mix a colour with black (f = share of black)."""
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02X%02X%02X" % tuple(round(c * (1 - f)) for c in (r, g, b))
