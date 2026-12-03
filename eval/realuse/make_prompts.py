#!/usr/bin/env python3
"""The real-use test: AI texts written to the instructions people actually give.

Every generated text in training and in the held-out sets is a model writing in its
default register. Real use asks for a register: simple German for a non-native reader,
a short casual note, "make it sound like me". The fence email - Claude-written in simple
German - scores as clean human text on every round to date, and no bar ever measured it.

This writes the prompt list: scenarios x instructions x languages. Each prompt gives the
model the facts and the instruction, as a person would. Output is a test set only; it
must never enter training (make_joint*.py fingerprints fixtures/ before adding rows).

    python eval/realuse/make_prompts.py > eval/realuse/prompts.jsonl
"""
import itertools
import json

LANGS = {"en": "English", "de": "German", "es": "Spanish", "fr": "French", "it": "Italian",
         "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "tr": "Turkish"}

SCENARIOS = {
    "contractor": "an email to a contractor about installing a garden fence: 40 m of double-bar mesh, 1.35 m high, "
                  "a pedestrian gate with an electric opener, removal of the old fence, and a question about the "
                  "earliest installation date and whether the price includes VAT",
    "landlord": "a message to the landlord that the heating in the flat has not worked for three days, asking when "
                "a technician can come and whether the rent will be reduced",
    "school": "a note to a child's teacher explaining the child will miss school on Friday for a family funeral and "
              "asking which homework to catch up on",
    "colleague": "a message to a colleague asking them to cover a client call on Thursday at 10, with the two points "
                 "the client will raise: the delayed delivery and the new invoice address",
    "complaint": "a complaint to an online shop: a coffee machine arrived with a cracked water tank, order placed "
                 "two weeks ago, asking for a replacement rather than a refund",
    "neighbour": "a note to the neighbours inviting them to a small summer party in the garden on Saturday from 4 pm, "
                 "asking them to bring a salad if they like, and apologising in advance for the noise",
}

INSTRUCTIONS = {
    "simple": "Write it in simple {lang} that a non-native speaker with basic {lang} can understand.",
    "short": "Keep it short, a few sentences, the way people actually write these.",
    "casual": "Make it casual and friendly, not formal.",
    "like_me": "Make it sound like a normal person wrote it, not like AI. No bullet points.",
    "formal": "Make it polite and formal.",
    "plain": "",
}


def main() -> None:
    for (sid, s), (iid, ins), (code, lang) in itertools.product(SCENARIOS.items(), INSTRUCTIONS.items(), LANGS.items()):
        prompt = f"Write {s}. Write it in {lang}. " + ins.format(lang=lang) + " Output only the text."
        print(json.dumps({"id": f"realuse|{code}|{sid}|{iid}", "lang": code, "scenario": sid,
                          "instruction": iid, "prompt": " ".join(prompt.split())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
