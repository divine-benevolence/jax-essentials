---
title: The Film
dek: "One line makes a program fifty times faster. The film shows why, and then four ways to lose the speed again without noticing it, and one way to lose something worse."
wide: true
bodyclass: no-terms
ten: |
  A weaver looks at a pattern once and punches it into cards. After that the loom weaves on its own, and very fast. The weaver need not be there any more.

  But the cards only fit cloth of one width. If you want a wider piece, you need new cards, and punching takes much longer than weaving. So it pays to choose one width and stay with it.
try: "Fold ten paper boats of the same size, then ten of ten different sizes. How often did you have to think anew?"
src: [blender, pocket-tts, tts-voices, ffmpeg]
---
{% include video.html %}

## How it was made

The loom, the punched cards and the board with eight chips were modelled and rendered in Blender. The times were measured on the machine that ran the examples of this guide. The voice is synthetic: Pocket TTS by Kyutai, an open speech model that runs on an ordinary processor, with the timbre of Peter Yearsley (public domain). A speech recognizer has listened to every scene and compared it with the script. The program that puts it all together is in [`tools/film`](https://github.com/divine-benevolence/jax-essentials/tree/main/tools/film).

## The text

{% include transcript.html %}
