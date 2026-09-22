# Style

Rules for everything this project writes: README, docs, tool descriptions, report strings, commit messages and the demo page. The feature layer checks most of them, and CI runs the README through `bloat-clearing gate`.

## The rules

1. No em-dashes. Use a full stop, a comma, a colon or parentheses.
2. No lists of three for rhythm. When there are three things, check that all three are needed and that the sentence would not read better with two.
3. No filler adverbs. Words like truly, really or ultimately add emphasis and carry no information, so cut them.
4. No questions as headings, and no opening question the next sentence answers. State the point.
5. No "not X but Y" frames. Say what the thing is.
6. Bullets should differ in shape. A list where every item opens with a bold label and a colon is a table in disguise, so make it a table or write prose.
7. Paragraphs and sentences should vary in length, the way they do when someone is thinking on the page.
8. No openers that praise the question and no sign-offs that offer more help.
9. Never name a competing product anywhere in the repository: code, docs, copy, fixtures and commit messages alike. Dependencies and datasets may be named where they are used.
10. No accuracy claims beyond what the tool measures and publishes itself. Every number in the docs comes from a script in this repository that reproduces it.

## When the gate fails

Fix the prose. Do not raise the threshold, and do not add an exception to the rules for our own files.

## Before a public post that claims a gap

Search the neighbouring space first (slop linters, rewriting skills, local detectors) and state the combination as the claim. Never write that nobody else does something.
