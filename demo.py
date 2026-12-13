"""Ręczne testowanie bramki: wklej e-mail, zakończ linią KONIEC (Ctrl+D kończy program).

    python demo.py            # tryb interaktywny
    python demo.py < mail.txt # e-mail(e) z pliku; kilka rozdzielonych linią KONIEC

Wymaga models/gateway.joblib, który zapisuje python main.py.
"""

import sys

from gateway import MODEL_PATH, load_gateway


def read_email(stream):
    """Czyta linie do 'KONIEC' albo końca wejścia; None, gdy nie ma już nic do oceny."""
    lines = []
    for line in stream:
        if line.strip() == "KONIEC":
            if "".join(lines).strip():
                break
            continue  # pusty blok przed KONIEC: czytaj dalej
        lines.append(line)
    return "".join(lines).strip() or None


def format_report(r):
    lines = [f"\nWERDYKT: {'PHISHING' if r['is_phishing'] else 'NIE PHISHING'}",
             f"  {'pewność bramki:':16}{r['probability']:6.1%}  (próg {r['threshold']:.1%})",
             f"  {'treść:':16}{r['text_probability']:6.1%}  wkład w decyzję {r['text_contribution']:+.2f}"]
    if r["links"]:
        label = f"linki ({len(r['links'])}):"
        lines.append(f"  {label:16}{'':6}  wkład w decyzję {r['links_contribution']:+.2f}")
        lines += [f"    {p:6.1%}  {url[:70]}" for url, p in sorted(r["links"], key=lambda x: -x[1])]
    else:
        lines.append("  linki: brak")
    main_factor = "linki" if abs(r["links_contribution"]) > abs(r["text_contribution"]) else "treść"
    lines.append(f"  o decyzji przesądziła głównie: {main_factor}")
    return "\n".join(lines)


def main():
    if not MODEL_PATH.exists():
        sys.exit("Brak models/gateway.joblib — najpierw uruchom: python main.py")
    gateway = load_gateway()
    while True:
        if sys.stdin.isatty():
            print("\nWklej e-mail i zakończ linią KONIEC:")
        text = read_email(sys.stdin)
        if text is None:
            break
        print(format_report(gateway.explain(text)))


if __name__ == "__main__":
    main()
