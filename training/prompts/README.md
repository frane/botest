# Generation prompts, one file per language

`gen.py` reads `<lang>.yaml` from this directory. Adding a language is adding a file;
no code changes.

```yaml
train:            # the instructions used for training data
  mirror: "... {words} ... {text}"
  polish: { light: "... {text}", medium: "... {text}", heavy: "... {text}" }
heldout:          # different wording, so the evaluation does not reward memorised prompts
  mirror: "... {words} ... {text}"
  polish: { light: "... {text}", medium: "... {text}", heavy: "... {text}" }
```

Rules a new file has to follow, because the data is only as good as these:

1. **Write the instruction in the language itself.** An English instruction asking for
   Spanish output produces a different distribution from a Spanish instruction, and the
   second is what a Spanish-speaking user will type.
2. **`mirror` must ask for a new text on the same subject, never a translation, a
   summary or a copy.** The human passage is the topic, not the source text.
3. **`polish` must ask for the language to be kept.** A revision that changes language
   makes the word-level diff, and therefore the token labels, meaningless.
4. **`heldout` must not reuse the training wording.** Train asks for a text on the same
   subject; held-out asks for an opening to be continued. Keep that difference.
5. **Keep the placeholders**: `{words}` and `{text}` in `mirror`, `{text}` in each
   `polish` level. `gen.py` refuses a file that drops one.
6. **No register instructions.** Nothing about tone, no "write naturally", no "avoid
   sounding like AI". The point is to collect what these models write when asked
   plainly; steering the style would teach the detector our own steering.

`tests/test_prompts.py` checks the shape of every file in this directory.
