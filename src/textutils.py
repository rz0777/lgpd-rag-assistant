import re

# hiragana/katakana, ideogramas CJK e hangul
_FOREIGN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def has_foreign_script(text: str) -> bool:
    return bool(_FOREIGN.search(text))