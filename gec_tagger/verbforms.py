"""Rule-based verb inflection for $TRANSFORM_VERB_* tags.

Penn Treebank tags: VB base, VBZ 3rd person singular, VBD past, VBN past
participle, VBG gerund. Regular verbs follow spelling rules. Irregular
ones come from the table below.
"""

from __future__ import annotations

VERB_TAGS = ("VB", "VBZ", "VBD", "VBN", "VBG")

_VOWELS = set("aeiou")

# base -> (VBZ, VBD, VBN, VBG). None means the base form itself.
_IRREGULAR: dict[str, tuple[str | None, str | None, str | None, str | None]] = {
    "arise": ("arises", "arose", "arisen", "arising"),
    "awake": ("awakes", "awoke", "awoken", "awaking"),
    "be": ("is", "was", "been", "being"),
    "bear": ("bears", "bore", "born", "bearing"),
    "beat": ("beats", "beat", "beaten", "beating"),
    "become": ("becomes", "became", "become", "becoming"),
    "begin": ("begins", "began", "begun", "beginning"),
    "bend": ("bends", "bent", "bent", "bending"),
    "bet": ("bets", "bet", "bet", "betting"),
    "bid": ("bids", "bade", "bidden", "bidding"),
    "bind": ("binds", "bound", "bound", "binding"),
    "bite": ("bites", "bit", "bitten", "biting"),
    "bleed": ("bleeds", "bled", "bled", "bleeding"),
    "blow": ("blows", "blew", "blown", "blowing"),
    "break": ("breaks", "broke", "broken", "breaking"),
    "breed": ("breeds", "bred", "bred", "breeding"),
    "bring": ("brings", "brought", "brought", "bringing"),
    "build": ("builds", "built", "built", "building"),
    "burn": ("burns", "burnt", "burnt", "burning"),
    "burst": ("bursts", "burst", "burst", "bursting"),
    "buy": ("buys", "bought", "bought", "buying"),
    "catch": ("catches", "caught", "caught", "catching"),
    "choose": ("chooses", "chose", "chosen", "choosing"),
    "cling": ("clings", "clung", "clung", "clinging"),
    "come": ("comes", "came", "come", "coming"),
    "cost": ("costs", "cost", "cost", "costing"),
    "creep": ("creeps", "crept", "crept", "creeping"),
    "cut": ("cuts", "cut", "cut", "cutting"),
    "deal": ("deals", "dealt", "dealt", "dealing"),
    "dig": ("digs", "dug", "dug", "digging"),
    "dive": ("dives", "dove", "dived", "diving"),
    "do": ("does", "did", "done", "doing"),
    "die": ("dies", "died", "died", "dying"),
    "draw": ("draws", "drew", "drawn", "drawing"),
    "dream": ("dreams", "dreamt", "dreamt", "dreaming"),
    "drink": ("drinks", "drank", "drunk", "drinking"),
    "drive": ("drives", "drove", "driven", "driving"),
    "eat": ("eats", "ate", "eaten", "eating"),
    "fall": ("falls", "fell", "fallen", "falling"),
    "feed": ("feeds", "fed", "fed", "feeding"),
    "feel": ("feels", "felt", "felt", "feeling"),
    "fight": ("fights", "fought", "fought", "fighting"),
    "find": ("finds", "found", "found", "finding"),
    "flee": ("flees", "fled", "fled", "fleeing"),
    "fly": ("flies", "flew", "flown", "flying"),
    "forbid": ("forbids", "forbade", "forbidden", "forbidding"),
    "forget": ("forgets", "forgot", "forgotten", "forgetting"),
    "forgive": ("forgives", "forgave", "forgiven", "forgiving"),
    "freeze": ("freezes", "froze", "frozen", "freezing"),
    "get": ("gets", "got", "gotten", "getting"),
    "give": ("gives", "gave", "given", "giving"),
    "go": ("goes", "went", "gone", "going"),
    "grind": ("grinds", "ground", "ground", "grinding"),
    "grow": ("grows", "grew", "grown", "growing"),
    "hang": ("hangs", "hung", "hung", "hanging"),
    "have": ("has", "had", "had", "having"),
    "hear": ("hears", "heard", "heard", "hearing"),
    "hide": ("hides", "hid", "hidden", "hiding"),
    "hit": ("hits", "hit", "hit", "hitting"),
    "hold": ("holds", "held", "held", "holding"),
    "hurt": ("hurts", "hurt", "hurt", "hurting"),
    "keep": ("keeps", "kept", "kept", "keeping"),
    "kneel": ("kneels", "knelt", "knelt", "kneeling"),
    "know": ("knows", "knew", "known", "knowing"),
    "lay": ("lays", "laid", "laid", "laying"),
    "lead": ("leads", "led", "led", "leading"),
    "lean": ("leans", "leant", "leant", "leaning"),
    "leap": ("leaps", "leapt", "leapt", "leaping"),
    "leave": ("leaves", "left", "left", "leaving"),
    "lend": ("lends", "lent", "lent", "lending"),
    "let": ("lets", "let", "let", "letting"),
    "lie": ("lies", "lay", "lain", "lying"),
    "light": ("lights", "lit", "lit", "lighting"),
    "lose": ("loses", "lost", "lost", "losing"),
    "make": ("makes", "made", "made", "making"),
    "mean": ("means", "meant", "meant", "meaning"),
    "meet": ("meets", "met", "met", "meeting"),
    "mislead": ("misleads", "misled", "misled", "misleading"),
    "mistake": ("mistakes", "mistook", "mistaken", "mistaking"),
    "overcome": ("overcomes", "overcame", "overcome", "overcoming"),
    "overhear": ("overhears", "overheard", "overheard", "overhearing"),
    "overtake": ("overtakes", "overtook", "overtaken", "overtaking"),
    "outrun": ("outruns", "outran", "outrun", "outrunning"),
    "pay": ("pays", "paid", "paid", "paying"),
    "put": ("puts", "put", "put", "putting"),
    "quit": ("quits", "quit", "quit", "quitting"),
    "read": ("reads", "read", "read", "reading"),
    "redo": ("redoes", "redid", "redone", "redoing"),
    "rid": ("rids", "rid", "rid", "ridding"),
    "ride": ("rides", "rode", "ridden", "riding"),
    "ring": ("rings", "rang", "rung", "ringing"),
    "rise": ("rises", "rose", "risen", "rising"),
    "run": ("runs", "ran", "run", "running"),
    "say": ("says", "said", "said", "saying"),
    "see": ("sees", "saw", "seen", "seeing"),
    "seek": ("seeks", "sought", "sought", "seeking"),
    "sell": ("sells", "sold", "sold", "selling"),
    "send": ("sends", "sent", "sent", "sending"),
    "set": ("sets", "set", "set", "setting"),
    "sew": ("sews", "sewed", "sewn", "sewing"),
    "shake": ("shakes", "shook", "shaken", "shaking"),
    "shine": ("shines", "shone", "shone", "shining"),
    "shoot": ("shoots", "shot", "shot", "shooting"),
    "show": ("shows", "showed", "shown", "showing"),
    "shrink": ("shrinks", "shrank", "shrunk", "shrinking"),
    "shut": ("shuts", "shut", "shut", "shutting"),
    "sing": ("sings", "sang", "sung", "singing"),
    "sink": ("sinks", "sank", "sunk", "sinking"),
    "sit": ("sits", "sat", "sat", "sitting"),
    "sleep": ("sleeps", "slept", "slept", "sleeping"),
    "slide": ("slides", "slid", "slid", "sliding"),
    "speak": ("speaks", "spoke", "spoken", "speaking"),
    "spend": ("spends", "spent", "spent", "spending"),
    "spill": ("spills", "spilt", "spilt", "spilling"),
    "spin": ("spins", "spun", "spun", "spinning"),
    "spit": ("spits", "spat", "spat", "spitting"),
    "split": ("splits", "split", "split", "splitting"),
    "spoil": ("spoils", "spoilt", "spoilt", "spoiling"),
    "spread": ("spreads", "spread", "spread", "spreading"),
    "spring": ("springs", "sprang", "sprung", "springing"),
    "stand": ("stands", "stood", "stood", "standing"),
    "steal": ("steals", "stole", "stolen", "stealing"),
    "stick": ("sticks", "stuck", "stuck", "sticking"),
    "sting": ("stings", "stung", "stung", "stinging"),
    "strike": ("strikes", "struck", "struck", "striking"),
    "swear": ("swears", "swore", "sworn", "swearing"),
    "sweep": ("sweeps", "swept", "swept", "sweeping"),
    "swim": ("swims", "swam", "swum", "swimming"),
    "swing": ("swings", "swung", "swung", "swinging"),
    "take": ("takes", "took", "taken", "taking"),
    "tie": ("ties", "tied", "tied", "tying"),
    "teach": ("teaches", "taught", "taught", "teaching"),
    "tear": ("tears", "tore", "torn", "tearing"),
    "tell": ("tells", "told", "told", "telling"),
    "think": ("thinks", "thought", "thought", "thinking"),
    "throw": ("throws", "threw", "thrown", "throwing"),
    "undergo": ("undergoes", "underwent", "undergone", "undergoing"),
    "understand": ("understands", "understood", "understood", "understanding"),
    "undo": ("undoes", "undid", "undone", "undoing"),
    "untie": ("unties", "untied", "untied", "untying"),
    "upset": ("upsets", "upset", "upset", "upsetting"),
    "wake": ("wakes", "woke", "woken", "waking"),
    "wear": ("wears", "wore", "worn", "wearing"),
    "weep": ("weeps", "wept", "wept", "weeping"),
    "win": ("wins", "won", "won", "winning"),
    "wind": ("winds", "wound", "wound", "winding"),
    "write": ("writes", "wrote", "written", "writing"),
}

# surface form -> (stem, tag) candidates. Irregulars are unambiguous.
_IRREGULAR_REVERSE: dict[str, list[tuple[str, str]]] = {}
for _stem, _forms in _IRREGULAR.items():
    for _tag, _form in zip(VERB_TAGS, (_stem, *_forms)):
        if _form is None:
            _form = _stem
        _IRREGULAR_REVERSE.setdefault(_form, []).append((_stem, _tag))

# Longer verbs stressed on the last syllable still double (admit, occur).
_DOUBLE_EXCEPTIONS = {
    "admit",
    "commit",
    "permit",
    "submit",
    "transmit",
    "omit",
    "begin",
    "equip",
    "occur",
    "prefer",
    "refer",
    "transfer",
    "defer",
    "stir",
    "control",
    "format",
    "handicap",
}

# Bases that already end in a doubled consonant (add, buzz). Collapsing them
# would give "ad" or "buz".
_VALID_DOUBLE_ENDINGS = {
    "add",
    "odd",
    "buzz",
    "fizz",
    "jazz",
    "egg",
    "err",
    "inn",
    "ebb",
}

# Verbs ending in -ie, to tell "dying" (die) from "carrying" (carry).
# Compounds are listed because suffix matching would also claim -y verbs whose
# stem ends in d, l or v (study, apply, rely).
_IE_VERBS = {
    "die",
    "lie",
    "tie",
    "vie",
    "untie",
    "underlie",
    "outlie",
    "overlie",
    "belie",
}

# CVC-shaped verbs that don't double despite the one-vowel heuristic.
_NO_DOUBLE = {"fix", "box", "fax", "wax", "mix", "tax", "bus", "gas", "yes"}


def _ends_cvc(word: str) -> bool:
    return (
        len(word) >= 3
        and word[-1] not in "aeiouwxy"
        and word[-2] in _VOWELS
        and word[-3] not in _VOWELS
    )


def _should_double(stem: str) -> bool:
    """Whether appending -ed/-ing doubles the final consonant of the stem."""
    if stem in _NO_DOUBLE:
        return False
    if stem in _DOUBLE_EXCEPTIONS:
        return True
    # One-vowel heuristic: stop, sit, run, hop double, but open, visit, listen don't.
    return sum(1 for ch in stem if ch in _VOWELS) == 1 and _ends_cvc(stem)


def _regular_forms(stem: str) -> dict[str, str]:
    """Generate VBZ/VBD/VBN/VBG forms of a regular verb stem."""
    forms: dict[str, str] = {}
    low = stem.lower()

    # have/be/do/go are irregular. Their VBZ forms come from the table.
    if low not in ("have", "be", "do", "go"):
        if low.endswith(("s", "x", "z", "ch", "sh")) or (
            low.endswith("o") and len(low) > 1 and low[-2] not in _VOWELS
        ):
            forms["VBZ"] = stem + "es"
        elif low.endswith("y") and len(low) > 1 and low[-2] not in _VOWELS:
            forms["VBZ"] = stem[:-1] + "ies"
        else:
            forms["VBZ"] = stem + "s"

    if low.endswith("e"):
        forms["VBD"] = stem + "d"
        forms["VBN"] = stem + "d"
    elif low.endswith("y") and len(low) > 1 and low[-2] not in _VOWELS:
        forms["VBD"] = stem[:-1] + "ied"
        forms["VBN"] = stem[:-1] + "ied"
    else:
        if _should_double(stem):
            forms["VBD"] = stem + stem[-1] + "ed"
            forms["VBN"] = stem + stem[-1] + "ed"
        else:
            forms["VBD"] = stem + "ed"
            forms["VBN"] = stem + "ed"

    if low.endswith("ie"):
        forms["VBG"] = stem[:-2] + "ying"
    elif low.endswith("e") and not low.endswith("ee"):
        forms["VBG"] = stem[:-1] + "ing"
    elif _should_double(stem):
        forms["VBG"] = stem + stem[-1] + "ing"
    else:
        forms["VBG"] = stem + "ing"

    return forms


def _collapse_doubled(base: str) -> str:
    """'stopp' -> 'stop', unless the doubled ending is legitimate (miss, add)."""
    if (
        len(base) >= 3
        and base[-1] == base[-2]
        and base[-1] not in _VOWELS
        and base not in _VALID_DOUBLE_ENDINGS
        and not base.endswith(("ss", "ll", "ff", "zz"))
    ):
        return base[:-1]
    return base


def _regular_stem(form: str, tag: str) -> str | None:
    """Recover the stem of a regular form. Candidate stems are kept only if
    they regenerate the form, since reversal is ambiguous (stopped, called,
    added)."""
    low = form.lower()
    if tag == "VB":
        return form

    candidates: list[str] = []
    if tag == "VBZ":
        if low.endswith("ies") and len(form) > 3:
            candidates.append(form[:-3] + "y")
        if low.endswith(("ches", "shes", "xes", "zes", "ses", "oes")) and len(form) > 4:
            candidates.append(form[:-2])
        if len(form) > 1:
            candidates.append(form[:-1])
    elif tag in ("VBD", "VBN"):
        if low.endswith("ied") and len(form) > 3:
            candidates.append(form[:-3] + "y")
        if low.endswith("ed") and len(form) > 2:
            base = form[:-2]
            collapsed = _collapse_doubled(base)
            candidates.extend([collapsed, base, base + "e"])
    elif tag == "VBG":
        if low.endswith("ying") and len(form) > 4:
            ie_candidate = form[:-4] + "ie"
            if ie_candidate in _IE_VERBS:
                candidates.append(ie_candidate)
            plain = form[:-3]
            candidates.extend([plain, plain + "y", _collapse_doubled(plain)])
        elif low.endswith("ing") and len(form) > 4:
            base = form[:-3]
            # A doubled consonant came from the spelling rule, so the
            # collapsed stem is the one to prefer.
            collapsed = _collapse_doubled(base)
            candidates.extend([collapsed, base] if collapsed != base else [base])
            candidates.append(base + "e")
    else:
        return None

    for stem in candidates:
        if stem and _regular_forms(stem).get(tag) == form:
            return stem
    # An unvalidated stem would corrupt tokens at decode time. None makes
    # callers fall back to $REPLACE_*.
    return None


def inflect(stem: str, tag: str) -> str | None:
    """Return the surface form of a VB base form for the given tag."""
    if tag == "VB":
        return stem
    irregular = _IRREGULAR.get(stem)
    if irregular is not None:
        form = irregular[VERB_TAGS.index(tag) - 1]
        return form if form is not None else stem
    return _regular_forms(stem).get(tag)


def uninflect(form: str, tag: str) -> tuple[str, str] | None:
    """Surface form and tag back to (stem, tag), or None if it doesn't fit."""
    candidates = _IRREGULAR_REVERSE.get(form)
    if candidates:
        for stem, stem_tag in candidates:
            if stem_tag == tag:
                return stem, tag
    stem = _regular_stem(form, tag)
    if stem is not None:
        return stem, tag
    return None


def verb_pair_tag(src: str, tgt: str) -> str | None:
    """A '$TRANSFORM_VERB_<tag1>_<tag2>' mapping src -> tgt, or None.

    The order is fixed so ambiguous pairs like walk/walked get one tag.
    Callers must run the agreement checks first: without a POS tagger, +-s
    pairs such as eat/eats match here too.
    """
    if src != tgt and src.lower() == tgt.lower():
        return None  # case change, not verb morphology

    # Candidate stems: src as base form, or un-inflected from each tag.
    for tag1 in VERB_TAGS:
        found = uninflect(src, tag1)
        if found is None:
            continue
        stem, _ = found
        for tag2 in VERB_TAGS:
            if tag2 == tag1:
                continue
            if inflect(stem, tag2) == tgt:
                return f"$TRANSFORM_VERB_{tag1}_{tag2}"
    return None


def apply_verb_transform(token: str, tag1: str, tag2: str) -> str | None:
    """Move a token from one verb form to another."""
    found = uninflect(token, tag1)
    if found is None:
        return None
    stem, _ = found
    return inflect(stem, tag2)
