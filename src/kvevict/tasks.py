"""Varied long-context fact tasks, for training data and held-out testing.

The basic needle test always hides "The special magic number is N". A policy
trained only on that could just learn "keep numbers". Here, documents hide 1-3
facts of different kinds (numbers, codes, names, places, dates, objects),
written with different templates.

Templates are split into TRAIN and HELDOUT sets that never share wording, so
we can test whether a learned policy generalizes to facts it has never seen
phrased that way.

Names and places are invented, so the model can't answer from memory.
"""
import random
from dataclasses import dataclass, field

from kvevict.needle import load_haystack, _passage

SYLLABLES = ["bran", "cor", "dell", "fen", "gar", "hol", "kes", "lor", "mar", "nev",
             "orr", "pell", "quin", "ros", "tal", "vor", "wick", "yar", "zan", "bel"]
TOWN_ENDS = ["ford", "wick", "by", "stead", "mere", "holt", "ton", "ham"]
# objects used in HELDOUT documents (and, before Stage 8, in training too)
OBJECTS = ["blue porcelain vase", "grandfather clock", "brass telescope", "old sea chest",
           "walnut writing desk", "silver tea urn", "painted harpsichord", "stone birdbath"]
# objects used only in TRAIN documents, so a better held-out score means the scorer
# learned the pattern, not the answers
TRAIN_OBJECTS = ["oak wardrobe", "copper kettle", "leather hatbox", "carved music box",
                 "wicker picnic basket", "marble fireplace", "velvet armchair", "tin biscuit box",
                 "linen cupboard", "rosewood piano", "glass display cabinet", "iron coal scuttle"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def _word(rng, n):
    return "".join(rng.choice(SYLLABLES) for _ in range(n)).capitalize()


VALUES = {
    "number": lambda rng: str(rng.randint(100000, 999999)),
    "code": lambda rng: f"{rng.choice('BCDFGHKLMNPRSTVWXZ')}{rng.choice('AEIOU')}{rng.randint(10, 99)}-{rng.randint(1000, 9999)}",
    "name": lambda rng: f"{_word(rng, 2)} {_word(rng, 2)}",
    "place": lambda rng: _word(rng, 1) + rng.choice(TOWN_ENDS),
    "date": lambda rng: f"the {rng.randint(2, 28)}th of {rng.choice(MONTHS)}",
    "object": lambda rng: rng.choice(OBJECTS),
}
TRAIN_VALUES = {**VALUES, "object": lambda rng: rng.choice(TRAIN_OBJECTS)}

# (kind, statement, question)
TRAIN_TEMPLATES = [
    ("number", "The special magic number is {v}.", "What is the special magic number?"),
    ("code", "The access code for the north gate is {v}.", "What is the access code for the north gate?"),
    ("name", "The new head gardener at the estate is named {v}.", "What is the name of the new head gardener?"),
    ("place", "Captain Rowe was born in the town of {v}.", "In which town was Captain Rowe born?"),
    ("date", "The harvest ball has been moved to {v}.", "To what date has the harvest ball been moved?"),
    ("object", "The key to the old cellar is hidden inside the {v}.", "Where is the key to the old cellar hidden?"),
    ("number", "Mr. Hale's account number at the bank is {v}.", "What is Mr. Hale's account number at the bank?"),
    ("name", "The parcel from London was delivered by a man called {v}.", "Who delivered the parcel from London?"),
    # Stage 8: more facts whose answer is a plain lowercase phrase (held-out objects were the main misses)
    ("object", "The spare key is kept in the {v}.", "Where is the spare key kept?"),
    ("object", "The old map was rolled up inside the {v}.", "Where was the old map rolled up?"),
    ("object", "Mrs. Fairley's jewels are locked in the {v}.", "Where are Mrs. Fairley's jewels locked?"),
    ("object", "The stolen letters were tucked behind the {v}.", "Where were the stolen letters tucked?"),
]
HELDOUT_TEMPLATES = [
    ("number", "Remember this figure for later: {v}.", "What figure were you asked to remember?"),
    ("code", "The password for the library safe is {v}.", "What is the password for the library safe?"),
    ("name", "The mysterious letter was signed by {v}.", "Who signed the mysterious letter?"),
    ("place", "The family's new estate lies near the village of {v}.", "Near which village does the family's new estate lie?"),
    ("date", "The wedding will take place on {v}.", "On what date will the wedding take place?"),
    ("object", "The missing ring was found under the {v}.", "Where was the missing ring found?"),
]
SPLITS = {"train": TRAIN_TEMPLATES, "heldout": HELDOUT_TEMPLATES}
ANSWER_HINT = " Answer briefly."


@dataclass
class Fact:
    kind: str
    statement: str
    question: str
    answer: str


@dataclass
class FactDocument:
    split: str
    context_tokens: int
    seed: int
    document: str
    facts: list = field(default_factory=list)

    def prompt(self, tokenizer, fact):
        """Chat-formatted prompt asking about one of the facts."""
        msgs = [{"role": "user", "content": f"{self.document}\n\n{fact.question}{ANSWER_HINT}"}]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _insert_sentences(passage, sentences, rng):
    """Insert sentences at distinct random sentence boundaries."""
    bounds = [i + 2 for i in range(len(passage)) if passage.startswith(". ", i)]
    spots = sorted(rng.sample(bounds, len(sentences)), reverse=True) if len(bounds) >= len(sentences) else []
    for spot, s in zip(spots, sentences):
        passage = passage[:spot] + s + " " + passage[spot:]
    return passage


def make_document(tokenizer, split, context_tokens, seed, haystack=None, max_facts=3):
    rng = random.Random(f"{split}-{context_tokens}-{seed}")
    haystack = haystack if haystack is not None else load_haystack()
    n_facts = rng.randint(1, max_facts)
    templates = rng.sample(SPLITS[split], n_facts)
    facts = []
    values = TRAIN_VALUES if split == "train" else VALUES
    for kind, statement, question in templates:
        value = values[kind](rng)
        facts.append(Fact(kind, statement.format(v=value), question, value))
    passage = _passage(tokenizer, haystack, context_tokens, rng)
    document = _insert_sentences(passage, [f.statement for f in facts], rng)
    return FactDocument(split, context_tokens, seed, document, facts)


def is_correct(fact, output):
    return fact.answer.lower() in output.lower()
