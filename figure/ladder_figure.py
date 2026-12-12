"""serve-ladder: draws ladder.svg, the figure of the README, from the README's own table of results (no other input).

One bar per rung of the table "Result": the rung's name above its bar, and the rate it held, in requests per second,
at the bar's end. The title gives the rate of the first rung and the rate of the last. No rate of the table is typed
here: the five names and the five rates are read in the table, and the program refuses a table that is not the one the
figure was drawn for (five rungs, the reference first, the highest rate last, and every rate within what the scale can
draw: 0.2 to 20 requests per second).
Usage: python3 -I -B figure/ladder_figure.py README.md figure/ladder.svg"""
import sys

BAR, SURFACE, INK, INK2, GRID = "#2a78d6", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
WIDTH, LEFT = 1350, 60
SCALE, FULL = 20.0, 1000.0      # a bar of SCALE requests/s would be FULL wide
TOP, STEP, THICK, ROUND = 196, 104, 46, 10
HEADER = "| rung | setup | requests/s held |"


def table(readme):
    """The rungs of the table "Result": [(name, rate as written), ...]."""
    lines = readme.split("\n")
    starts = [i for i, line in enumerate(lines) if line.startswith(HEADER)]
    if len(starts) != 1:
        raise SystemExit("refused: the table of results is not found once")
    rows = []
    for line in lines[starts[0] + 2:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows.append((cells[0], cells[2] if len(cells) > 2 else ""))     # a row without its rate is refused below
    try:
        rates = [float(rate) for _, rate in rows]
    except ValueError:
        raise SystemExit("refused: a row of the table of results has no rate that can be read")
    shortest = SCALE * ROUND / FULL     # under this rate, a bar would be shorter than its rounded end
    if (len(rows) != 5 or rows[0][0] != "reference" or max(rates) != rates[-1]
            or not all(shortest <= rate <= SCALE for rate in rates)):
        raise SystemExit("refused: the table of results is not the one this figure was drawn for")
    return rows


def text(x, y, size, words, fill=INK, bold=False):
    words = words.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return '<text x="%.1f" y="%.1f" font-size="%d"%s fill="%s">%s</text>' % (
        x, y, size, ' font-weight="bold"' if bold else "", fill, words)


def bar(x0, y, width):
    """A bar that starts on the axis, with a rounded end."""
    x1 = x0 + width
    return ('<path d="M%.1f %.1f H%.1f Q%.1f %.1f %.1f %.1f V%.1f Q%.1f %.1f %.1f %.1f H%.1f Z" fill="%s"/>'
            % (x0, y, x1 - ROUND, x1, y, x1, y + ROUND, y + THICK - ROUND, x1, y + THICK, x1 - ROUND, y + THICK, x0, BAR))


def main(source, target):
    with open(source, encoding="utf-8") as f:
        rows = table(f.read())
    height = TOP + (len(rows) - 1) * STEP + 50 + THICK + 36
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
           'font-family="Helvetica, Arial, sans-serif">' % (WIDTH, height, WIDTH, height),
           '<rect width="%d" height="%d" fill="%s"/>' % (WIDTH, height, SURFACE),
           text(LEFT, 72, 50, "Same model, same two GPUs:", bold=True),
           text(LEFT, 128, 50, "from %s to %s requests per second" % (rows[0][1], rows[-1][1]), bold=True),
           text(LEFT, 174, 28, "Rate held within a fixed response-time target, by serving setup", INK2),
           '<line x1="%d" x2="%d" y1="%d" y2="%d" stroke="%s" stroke-width="2"/>'
           % (LEFT, LEFT, TOP + 40, TOP + (len(rows) - 1) * STEP + 50 + THICK + 12, GRID)]
    for i, (name, rate) in enumerate(rows):
        y = TOP + i * STEP
        width = FULL * float(rate) / SCALE
        out.append(text(LEFT + 14, y + 34, 32, name, bold=True))
        out.append(bar(LEFT + 1, y + 50, width))
        out.append(text(LEFT + width + 18, y + 50 + THICK - 9, 42, rate, bold=True))
    out.append("</svg>")
    with open(target, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("rungs: " + "; ".join("%s %s" % row for row in rows))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
