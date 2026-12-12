from voxsight.chunker import Chunker


def run(pieces):
    chunker, out = Chunker(), []
    for p in pieces:
        out += chunker.push(p)
    return out + chunker.flush()


def test_first_chunk_is_short():
    pieces = ["The", " circle", " in", " this", " picture", " is", " red", "."]
    assert run(pieces)[0] == "The circle in this"


def test_words_split_across_tokens_stay_whole():
    assert run(["Base", "ball", " game", "."]) == ["Baseball game."]


def test_decimal_point_is_not_a_sentence_end():
    assert run(["It", " is", " 3", ".", "5", " m", "."]) == ["It is 3.5 m."]


def test_nothing_is_lost():
    text = "Yes, there are two cats sleeping on a pink blanket next to remotes."
    pieces = [text[i:i + 3] for i in range(0, len(text), 3)]
    assert " ".join(run(pieces)).replace(" ", "") == text.replace(" ", "")
