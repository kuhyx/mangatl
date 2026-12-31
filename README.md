# The `mangatl` tool turns Japanese manga into English

`mangatl` does Japanese → English manga translation, all local and all FOSS.
You drop a page in a browser window.
You get back an English page with the text set in place.
No data leaves the box.

We built it for an Arch Linux box with an NVIDIA RTX 3090.
The design puts the best translation first.
It puts speed in the back seat.

## LibreTranslate does not do the job well

You can use LibreTranslate, and the tool calls it as a fall-back.
But Argos and LibreTranslate use a broad NMT model for the whole web.
Broad `ja→en` models fail to grasp the way that manga speaks.
Manga drops the subject and drops pronouns.
Each line needs the lines next to it for its sense.
Manga has honorifics and clipped forms of speech.
Some tests took loose Japanese speech from the text lines of films.
On that text, broad models get about 8 BLEU.
A model that knows this kind of text earns about 18 points of BLEU.
That gap hides a much worse gap, since BLEU ranks manga translation wrong.
The OpenMantra work found a strange case.
Folks liked one tool best, but it scored a worse BLEU.
But BLEU gave the best score to the tool that they liked less.

These things lift the translation most, and the first one helps the most.

1. **The tool turns a whole page in one go, in the right read order.**
   In Japanese, the lines next to a line fix its pronouns.
   They show if the one who speaks is a man or a girl too.
   A bubble-by-bubble translation throws that out before the model sees it.
2. **The tool asks a local LLM that its team tuned to take commands.**
   It does not use a strict NMT model.
3. **Each prompt gets the glossary of the series.**
   A strict check takes the next turn.
   It asks once more for each line that skipped a term.
4. **The model does a second pass and grades its own draft.**
5. **A round trip checks the final text (QE).**
   It turns the text back to Japanese and scores the match with `chrF`.

The tool has all five.
The first four do their work by default.

## These steps get you on your way

```bash
./scripts/install-arch.sh          # it sets up the drivers, models, fonts, and services with no help from you
./run.sh                           # it starts all parts, waits, and shows the UI
```

`run.sh stop` shuts it all down.
You need that step, since `llama-server` pins about 10 GB of VRAM.
So the install adds the services but does **not** start them at sign in.
You start them for a translation session.
Once you stop them, you get the card back.

```bash
./run.sh          # it starts both services and shows http://127.0.0.1:8781
./run.sh stop     # it stops both and frees the VRAM
./run.sh status   # it shows what runs and how much VRAM it holds
./run.sh logs     # it tails the LLM log
```

Both services free the card after ten minutes with no work.

My manga app can send a page to `POST /api/letter`.
It gets the same page back in English.
The server does not keep that page.
It gives back 422 if it finds no text.
It gives back 503 if the model does not start.

With no browser, it turns a whole chapter.
It takes the sense of each page on to the next page.

```bash
mangatl batch ~/scans/ch-01 --out ~/out/ch-01
```

### You may run ollama on this box

`llm_base_url` takes any end point that speaks the OpenAI API.
So an `ollama` install does the job with no change to the code.
It skips the whole `llama.cpp` build too.

```bash
export MANGATL_LLM_BASE_URL=http://127.0.0.1:11434/v1
export MANGATL_LLM_MODEL=qwen3:30b-a3b
mangatl serve
```

We checked the full path on an RTX 3090 with `qwen3:30b-a3b`.
The page had 5 bubbles, and the tool found them at about 0.95 trust.
It read them with OCR.
It did the translation in the right-to-left read order.
Then it wiped the old text and set the new text.
All of that took about 55 seconds, with the first load of the model.
A `batch` of two pages takes about 81 seconds, with the default grade pass on.

That run shows that the sense moves from page to page.
On page two, the tool turned `駅に着いたよ` to `I got here early!`.
The tool took the train stop from page one.
The line `さっき電話したけど出なかった` has no subject.
The tool turned it to `I called her … but she didn't answer`.
So the tool kept track of "her" past the edge of the page.
That fact makes the whole case for a whole-page translation.
Such a translation keeps the sense from page to page.

## The tool runs each page through these stages

```
upload → detect (YOLO seg) → reading order (RTL X/Y-cut) → OCR (manga-ocr)
       → translate (whole page, local LLM, glossary + context + critique)
       → inpaint (AOT-GAN) → typeset (auto-fit into inscribed rect) → PNG
```

Each stage has a `Protocol` in `mangatl/ports.py`.
The pipeline calls these protocols and never calls a real adapter.
So you can swap a back end and keep the stage code.
And the whole test suite runs its tests with no ML code in place.

These lines list the default for each stage, its licence, and notes.

- The **detect** stage runs `kitsumed/yolov8m_seg-speech-bubble` (an ONNX export) with `GPL-3.0`.
  The data in the export gives Ultralytics `AGPL-3.0` as the licence.
  It gives back masks, not just the box round each bubble.
  We moved the code that cleans up what it gives back to `numpy`.
- The **OCR** stage runs `mayocream/manga-ocr-onnx` with `Apache-2.0`.
  That model makes an export of `kha-white/manga-ocr-base`.
  It takes about 440 MB.
  It reads text that runs down the page, and it reads furigana.
  It reads text with more than one line in one pass.
  It does its beam search in `numpy`.
- The **translate** stage asks `Qwen3-14B-Instruct` through `llama-server`, with `Apache-2.0`.
  It takes the whole page, the glossary, and the grade pass.
- The **inpaint** stage runs AOT-GAN (`mayocream/aot-inpainting`) with MIT.
  It does real inpaint work, and its model draws new art.
  With no weights, it makes a plain fill of the shape.
- The **typeset** stage runs Pillow and Comic Neue with `OFL-1.1`.
  We may **not** share the Wild Words and Blambot fonts.

## These checks guard the code

```bash
make check      # it runs these tools: `ruff format --check`, `ruff check`, `mypy --strict`, `pytest`
```

Each night the PC runs `scripts/nightly.sh`, which runs `ruff format` and the tests.

- `ruff` runs with `select = ["ALL"]` and skips five rules.
  The docs say why we skip each one.
  The `ruff` docs show that four of them clash with its own rules.
- The gates run `mypy --strict` and eight more error codes that strict mode leaves out.
- The gates run `pytest --cov-branch --cov-fail-under=100`.
  **No `pragma: no cover` lets code slip out.**
  `exclude_lines` holds only `if TYPE_CHECKING:` and `if __name__ == "__main__":`.
  Those lines hold no code that runs, by their own kind.
- A job of its own does the `integration` tests.
  It installs the `[ml]` add-on, so `onnxruntime` runs its work on the CPU.
  It has no `torch`, so it has no Intel MKL and no NVIDIA wheels.
  `scripts/check_foss_ml.sh` checks that.
  The job runs the AOT-GAN, OCR, and bubble models on the *real* runtime.
  A fake that does more than the real thing hides bugs.
  That fact let a Tensor with no `__round__` slip past a green suite.
  The 100% gate joins both runs, so no half can drop coverage on its own.

  ```bash
  pip install -e '.[ml,dev]'
  pytest tests/integration --override-ini="testpaths=tests/integration"
  ```

## The code has the AGPL licence

The code has the `AGPL-3.0-or-later` licence.
LibreTranslate and the GPL weights of the bubble model match that licence.

## This note sets the bounds of the tool

This tool does translation on your own box, and it hosts nothing.
You break the law if you turn a work that is not yours.
And it makes no odds which tool made the translation.
We left out three things by choice.
The tool has no way to grab raw scans.
It ships no font that we may not share.
It hosts no shelf of works.
