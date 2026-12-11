"""Gradio reading assistant: paste Sanskrit, get words, look each one up.

    python -m src.padaccheda.app --system byt5 --checkpoint models/padaccheda/byt5

Glosses are possible dictionary meanings of the lemma, not a translation of
the word in its context, and the splitter can be wrong; the page says so.
"""
import argparse
import html
from pathlib import Path

import gradio as gr

from src.padaccheda.lexicon import Candidate, Lexicon
from src.padaccheda.pipeline import Padaccheda, load_system

# Bhagavadgītā verses: the Gītā is not in DCS, so no model has seen them.
EXAMPLES = [
    "कर्मण्येवाधिकारस्ते मा फलेषु कदाचन । मा कर्मफलहेतुर्भूर्मा ते सङ्गोऽस्त्वकर्मणि ॥",
    "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः । मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥",
    "vāsāṃsi jīrṇāni yathā vihāya navāni gṛhṇāti naro 'parāṇi",
]

NOTE = ("Splits come from a neural model and can be wrong. Meanings are possible dictionary "
        "senses of the lemma (DCS, CC BY 4.0; Monier-Williams 1899 via Cologne, CC BY-NC-SA 3.0), "
        "not a translation of the word in context.")


def render_candidates(word: str, candidates: list[Candidate]) -> str:
    if not candidates:
        return f"<p><b>{html.escape(word)}</b>: not in the dictionary.</p>"
    total = sum(c.count for c in candidates)
    parts = []
    for c in candidates:
        share = f" · {c.count / total:.0%} of {total} DCS occurrences" if total else " · headword match"
        senses = c.meanings[:6] or ["—"]
        mw = "".join(f"<li>{html.escape(s)}</li>" for s in c.mw[:4])
        parts.append(
            f"<h4>{html.escape(c.lemma)} <small>{html.escape(c.grammar)}{share}</small></h4>"
            f"<p>{html.escape('; '.join(senses))}</p>"
            + (f"<details><summary>Monier-Williams</summary><ul>{mw}</ul></details>" if mw else "")
        )
    return f"<p>Possible lemmas of <b>{html.escape(word)}</b>:</p>" + "".join(parts)


def build_app(pipe: Padaccheda) -> gr.Blocks:
    def segment(text: str):
        text = (text or "").strip()
        if not text:
            return "", gr.update(choices=[], value=None), [], ""
        words = pipe.words(text)
        choices = [(w, str(i)) for i, w in enumerate(words)]
        return pipe.split(text), gr.update(choices=choices, value=None), words, ""

    def explain(index: str | None, words: list[str]) -> str:
        if index is None or not words:
            return ""
        word = words[int(index)]
        return render_candidates(word, pipe.lookup(word))

    with gr.Blocks(title="Padaccheda") as demo:
        gr.Markdown("## Padaccheda — Sanskrit word splitter\nPaste a line in Devanagari or IAST. "
                    "The model undoes sandhi and splits compounds (members joined by `-`); "
                    "click a word to see its possible lemmas and meanings.")
        source = gr.Textbox(label="Sanskrit text", lines=3)
        run = gr.Button("Split", variant="primary")
        gr.Examples(EXAMPLES, inputs=source)
        output = gr.Textbox(label="Split text", interactive=False)
        chips = gr.Radio(label="Words", choices=[])
        details = gr.HTML()
        words = gr.State([])
        gr.Markdown(f"<small>{NOTE}</small>")

        for event in (run.click, source.submit):
            event(segment, source, [output, chips, words, details])
        chips.change(explain, [chips, words], details)
    return demo


def main():
    ap = argparse.ArgumentParser(description="Padaccheda reading assistant")
    ap.add_argument("--system", default="byt5", choices=["identity", "lstm", "byt5"])
    ap.add_argument("--checkpoint", default="models/padaccheda/byt5")
    ap.add_argument("--data-dir", default="data/padaccheda")
    ap.add_argument("--lexicon", default="data/padaccheda/lexicon.sqlite")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    splitter = load_system(args.system, args.checkpoint, Path(args.data_dir), batch_size=16)
    pipe = Padaccheda(splitter, Lexicon(Path(args.lexicon)))
    build_app(pipe).launch(server_port=args.port, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
