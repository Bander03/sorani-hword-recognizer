"""Sorani-HWord Recognizer: offline recognition of handwritten Central Kurdish (Sorani) words.

    from sorani_hwr import Recognizer, read_image
    rec = Recognizer()                                   # loads the three models (ensemble)
    result = rec.recognize([read_image("word.png")])[0]
    print(result["text"], result["confidence"])
"""
from .preprocess import preprocess, read_image
from .recognizer import Lexicon, Recognizer
from .text import normalize, to_standard

__version__ = "1.1.0"
__all__ = ["Recognizer", "Lexicon", "preprocess", "read_image", "normalize", "to_standard", "__version__"]
