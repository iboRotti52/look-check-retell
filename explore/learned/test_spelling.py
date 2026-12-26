"""What counts as a broken word, and that the search can only write whole words."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spelling as M  # noqa: E402

WORDS = frozenset("a giraffe giraffes stands in field tarmac the".split())


def test_broken():
    assert M.broken("a giraf stands in a field", WORDS) == 1 and M.broken("a giraffe stands in a field", WORDS) is None and M.broken("a ballerina stands", WORDS) is None and M.broken("beans beans and rice", WORDS | {"beans", "and", "rice"}) == 1


def test_only_whole_words_can_be_written():
    import torch
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    from lcr import config
    tok = AutoTokenizer.from_pretrained(config.BLIP_NAME); S = M.Speller(SimpleNamespace(tok=tok, sep=tok.sep_token_id, bos=30522), WORDS); S.locked, S.not_again = -1, None; ids = lambda t: torch.tensor([30522, *tok.convert_tokens_to_ids(t)]); names = lambda x: set(tok.convert_ids_to_tokens(x))
    assert names(S.allowed(0, ids(["a", "gi", "##raf"]))) == {"##fe"}; end = names(S.allowed(0, ids(["a", "gi", "##raf", "##fe"]))); assert "##s" in end and "stands" in end and "[SEP]" in end and "dog" not in end and "##raf" not in end


def test_the_repair_module_knows_every_name_it_uses():
    from lcr import claims
    assert M.claims is claims
