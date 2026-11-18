"""Shared target-language catalog, exposed to the browser by the server."""
LANGUAGES = {
    'English': 'en', 'Spanish': 'es', 'French': 'fr', 'German': 'de',
    'Italian': 'it', 'Portuguese': 'pt', 'Dutch': 'nl', 'Polish': 'pl',
    'Ukrainian': 'uk', 'Russian': 'ru', 'Greek': 'el', 'Turkish': 'tr',
    'Arabic': 'ar', 'Hebrew': 'he', 'Persian': 'fa', 'Urdu': 'ur',
    'Hindi': 'hi', 'Punjabi (Gurmukhi)': 'pa-Guru',
    'Punjabi (Shahmukhi)': 'pa-Arab', 'Bengali': 'bn', 'Gujarati': 'gu',
    'Marathi': 'mr', 'Tamil': 'ta', 'Telugu': 'te', 'Kannada': 'kn',
    'Malayalam': 'ml', 'Nepali': 'ne', 'Chinese (Simplified)': 'zh-Hans',
    'Chinese (Traditional)': 'zh-Hant', 'Japanese': 'ja', 'Korean': 'ko',
    'Vietnamese': 'vi', 'Thai': 'th', 'Indonesian': 'id', 'Malay': 'ms',
    'Swahili': 'sw', 'Tagalog': 'tl', 'Romanian': 'ro', 'Swedish': 'sv',
}

# Qwen3 (Qwen3 launch blog, "Multilingual Support" table of 119 languages and dialects;
# the Qwen3-8B model card says "100+ languages and dialects"). The table names 37 of the
# options above directly. It lists "Punjabi" without a script and does not name Western
# Punjabi / Shahmukhi, so Shahmukhi is not offered with Qwen3 models.
QWEN3_UNSUPPORTED = {'Punjabi (Shahmukhi)'}


def languages_for_tag(tag):
    """Target languages offered for a local model tag (all of them for unknown families).

    Gemma 4 (Google: "pre-trained on 140+ languages", no named list) produced the correct
    script for all 39 options in a direct test, including real Punjabi in both scripts."""
    if tag.startswith('qwen3'):
        return [name for name in LANGUAGES if name not in QWEN3_UNSUPPORTED]
    return list(LANGUAGES)

# Native script(s) per target, as the first word of Unicode character names. Used to catch
# wrong-script output (e.g. Gurmukhi when Shahmukhi was asked) and stray Chinese characters,
# a known Qwen failure. Latin letters are always allowed (names, English code-switching).
SCRIPTS = {
    'Ukrainian': {'CYRILLIC'}, 'Russian': {'CYRILLIC'}, 'Greek': {'GREEK'},
    'Arabic': {'ARABIC'}, 'Persian': {'ARABIC'}, 'Urdu': {'ARABIC'}, 'Punjabi (Shahmukhi)': {'ARABIC'},
    'Hebrew': {'HEBREW'}, 'Hindi': {'DEVANAGARI'}, 'Marathi': {'DEVANAGARI'}, 'Nepali': {'DEVANAGARI'},
    'Punjabi (Gurmukhi)': {'GURMUKHI'}, 'Bengali': {'BENGALI'}, 'Gujarati': {'GUJARATI'},
    'Tamil': {'TAMIL'}, 'Telugu': {'TELUGU'}, 'Kannada': {'KANNADA'}, 'Malayalam': {'MALAYALAM'},
    'Thai': {'THAI'}, 'Chinese (Simplified)': {'CJK'}, 'Chinese (Traditional)': {'CJK'},
    'Japanese': {'CJK', 'HIRAGANA', 'KATAKANA'}, 'Korean': {'HANGUL', 'CJK'},
}
EAST_ASIAN = {'CJK', 'HIRAGANA', 'KATAKANA', 'HANGUL'}
# Letters used in romanized Indic transliteration (IAST/ISO 15919) but in none of the
# Latin-script target languages offered ("ś" is excluded because Polish uses it).
TRANSLITERATION = set('āīūṛṝḷṅṇṭḍṣṁḥ')


def script_problem(text, target):
    """Describe a script error in one translated line, or return None."""
    import unicodedata
    found = {unicodedata.name(ch, '?').split()[0] for ch in text if ch.isalpha()}
    native = SCRIPTS.get(target, {'LATIN'})
    stray = (found & EAST_ASIAN) - native
    if stray:
        names = sorted({{'CJK': 'Chinese', 'HIRAGANA': 'Japanese', 'KATAKANA': 'Japanese', 'HANGUL': 'Korean'}[s] for s in stray})
        return f'contains {"/".join(names)} characters that do not belong in {target}'
    if 'LATIN' in native and sum(ch in TRANSLITERATION for ch in text) >= 2:
        return f'looks like a romanized transliteration of the original, not a {target} translation'
    foreign = found - native - {'LATIN'}
    if foreign and not found & native:
        return f'is written in {"/".join(sorted(foreign)).title()} script instead of {target}'
    return None
