import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pptx_writer import Deck
FIG = Path(__file__).resolve().parents[1] / "figures"
cases = {
    "blank": lambda s: None,
    "text": lambda s: s.text(1, 1, 5, 1, ["hello **bold**", ("sub", 1)]),
    "shape": lambda s: s.shape(1, 1, 2, 1, text="box"),
    "arrow": lambda s: s.shape(1, 1, 1, 0.5, prst="rightArrow"),
    "image": lambda s: s.image(FIG / "test.png", 1, 1, 6, 3),
    "table": lambda s: s.table(1, 1, [2, 2], [["a", "b"], ["c", "d"]]),
}
for name, f in cases.items():
    d = Deck("t", "a"); s = d.add(); f(s); s.notes = "note line"
    d.save(Path(__file__).parent / f"case_{name}.pptx")
