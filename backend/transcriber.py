import os
import re
import numpy as np
from faster_whisper import WhisperModel

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8",
    cpu_threads=min(4, os.cpu_count() or 2),
)

REPEAT_RE = re.compile(r"(\b\S+\b)(?:\s+\1){2,}", re.UNICODE)

# Bilingual code-switching prompts for all supported languages so English stays in Latin
# and the target language outputs in its own native script.
BILINGUAL_PROMPTS = {
    "auto": (
        "Hello, my name is Sahil and I am from Bangalore. "
        "नमस्ते, मेरा नाम साहिल है। ನನ್ನ ಹೆಸರು ಸಾಹಿಲ್. என் பெயர் சாஹில். నా పేరు సాహిల్. "
        "This is a real-time multilingual speech to text service."
    ),
    "hi-IN": "Hello, my name is Sahil. नमस्ते, मेरा नाम साहिल है और मैं बेंगलुरु से हूँ। I am speaking in English and Hindi.",
    "kn-IN": "Hello, my name is Sahil. ನನ್ನ ಹೆಸರು ಸಾಹಿಲ್ ಮತ್ತು ನಾನು ಬೆಂಗಳೂರಿನವನು. I am speaking in English and Kannada.",
    "ta-IN": "Hello, my name is Sahil. என் பெயர் சாஹில், நான் பெங்களூரில் இருக்கிறேன். I am speaking in English and Tamil.",
    "te-IN": "Hello, my name is Sahil. నా పేరు సాహిల్, నేను బెంగళూరులో ఉన్నాను. I am speaking in English and Telugu.",
    "mr-IN": "Hello, my name is Sahil. माझे नाव साहिल आहे आणि मी बेंगळुरूमध्ये राहतो. I am speaking in English and Marathi.",
    "bn-IN": "Hello, my name is Sahil. আমার নাম সাহিল এবং আমি বেঙ্গালুরুতে থাকি। I am speaking in English and Bengali.",
    "gu-IN": "Hello, my name is Sahil. મારું નામ સાહિલ છે અને હું બેંગલુરુમાં રહું છું. I am speaking in English and Gujarati.",
    "ml-IN": "Hello, my name is Sahil. എന്റെ പേര് സാഹിൽ എന്നാണ്, ഞാൻ ബെംഗളൂരുവിലാണ്. I am speaking in English and Malayalam.",
    "pa-IN": "Hello, my name is Sahil. ਮੇਰਾ ਨਾਮ ਸਾਹਿਲ ਹੈ ਅਤੇ ਮੈਂ ਬੰਗਲੌਰ ਵਿੱਚ ਰਹਿੰਦਾ ਹਾਂ। I am speaking in English and Punjabi.",
    "ur-IN": "Hello, my name is Sahil. میرا نام ساحل ہے اور میں بنگلور میں رہتا ہوں۔ I am speaking in English and Urdu.",
    "es-ES": "Hello, my name is Sahil. Hola, mi nombre es Sahil y vivo en Bangalore. I am speaking in English and Spanish.",
    "fr-FR": "Hello, my name is Sahil. Bonjour, je m'appelle Sahil et j'habite à Bangalore. I am speaking in English and French.",
    "de-DE": "Hello, my name is Sahil. Hallo, mein Name ist Sahil und ich wohne in Bangalore. I am speaking in English and German.",
    "ar-SA": "Hello, my name is Sahil. مرحباً، اسمي ساحل وأنا من بنغالور. I am speaking in English and Arabic.",
    "ja-JP": "Hello, my name is Sahil. こんにちは、私の名前はサヒルです。バンガロールに住んでいます。 I am speaking in English and Japanese.",
}

HINGLISH_TO_HI = {
    "main": "मैं", "mein": "में", "hum": "हम", "tum": "तुम", "aap": "आप",
    "mera": "मेरा", "meri": "मेरी", "mere": "मेरे", "mujhe": "मुझे",
    "hai": "है", "hain": "हैं", "hoon": "हूँ", "hun": "हूँ", "ho": "हो",
    "kar": "कर", "karo": "करो", "karna": "करना", "raha": "रहा", "rahi": "रही",
    "kya": "क्या", "kyun": "क्यों", "kaise": "कैसे", "kahan": "कहाँ", "kab": "कब",
    "nahi": "नहीं", "nahin": "नहीं", "aur": "और", "bhi": "भी", "toh": "तो",
    "se": "से", "ko": "को", "ka": "का", "ki": "की", "ke": "के", "par": "पर",
    "abhi": "अभी", "bahut": "बहुत", "achha": "अच्छा", "theek": "ठीक", "baat": "बात",
    "namaste": "नमस्ते", "dhanyavad": "धन्यवाद", "shukriya": "शुक्रिया", "hindi": "हिंदी",
}

KANGLISH_TO_KN = {
    "naanu": "ನಾನು", "nanu": "ನಾನು", "nanna": "ನನ್ನ", "nanage": "ನನಗೆ",
    "neevu": "ನೀವು", "nivu": "ನೀವು", "nimma": "ನಿಮ್ಮ", "nimage": "ನಿಮಗೆ",
    "hesaru": "ಹೆಸರು", "hegiddira": "ಹೇಗಿದ್ದೀರಾ", "chennagiddini": "ಚೆನ್ನಾಗಿದ್ದೀನಿ",
    "iddini": "ಇದ್ದೀನಿ", "iddene": "ಇದ್ದೇನೆ", "ide": "ಇದೆ", "illa": "ಇಲ್ಲ",
    "howdu": "ಹೌದು", "haudu": "ಹೌದು", "sari": "ಸರಿ", "gottu": "ಗೊತ್ತು", "gottilla": "ಗೊತ್ತಿಲ್ಲ",
    "bengalurinalli": "ಬೆಂಗಳೂರಿನಲ್ಲಿ", "bengaluru": "ಬೆಂಗಳೂರು", "mane": "ಮನೆ", "kelasa": "ಕೆಲಸ",
    "oota": "ಊಟ", "neeru": "ನೀರು", "banni": "ಬನ್ನಿ", "hogi": "ಹೋಗಿ", "maadi": "ಮಾಡಿ",
    "heli": "ಹೇಳಿ", "yaake": "ಯಾಕೆ", "elli": "ಎಲ್ಲಿ", "yaavaga": "ಯಾವಾಗ", "eshtu": "ಎಷ್ಟು",
    "tumba": "ತುಂಬಾ", "swalpa": "ಸ್ವಲ್ಪ", "eega": "ಈಗ", "namaskara": "ನಮಸ್ಕಾರ", "kannada": "ಕನ್ನಡ",
}

def convert_mixed_tokens(text: str, lang_mode: str) -> str:
    tokens = text.split(" ")
    out = []
    for i, tok in enumerate(tokens):
        m = re.match(r"^([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)\$", tok)
        if not m:
            out.append(tok)
            continue
        prefix, word, suf = m.groups()
        low = word.lower()
        if low == "hi" and i == 0:
            out.append(tok)
        elif lang_mode == "kn-IN" and low in KANGLISH_TO_KN:
            out.append(f"{prefix}{KANGLISH_TO_KN[low]}{suf}")
        elif lang_mode in ("auto", "hi-IN") and low in HINGLISH_TO_HI:
            out.append(f"{prefix}{HINGLISH_TO_HI[low]}{suf}")
        elif lang_mode == "auto" and low in KANGLISH_TO_KN:
            out.append(f"{prefix}{KANGLISH_TO_KN[low]}{suf}")
        else:
            out.append(tok)
    return " ".join(out)

def transcribe_pcm_chunk(pcm_bytes: bytes, lang_mode: str = "auto") -> dict:
    audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(audio_np))) if len(audio_np) else 0.0

    if len(audio_np) < 4800 or peak < 0.003:
        return {"text": "", "language": ""}

    if peak < 0.5:
        audio_np = audio_np * (0.5 / peak)

    # Only lock language="en" in English-Only mode; for every other language use
    # language=None + bilingual prompt so English stays in Latin and the second
    # language renders in its native script.
    target_lang = "en" if lang_mode == "en-IN" else None
    prompt = None if target_lang == "en" else BILINGUAL_PROMPTS.get(lang_mode, BILINGUAL_PROMPTS["auto"])

    segments, info = model.transcribe(
        audio_np,
        language=target_lang,
        initial_prompt=prompt,
        beam_size=3,
        best_of=1,
        temperature=0.0,
        condition_on_previous_text=False,
        compression_ratio_threshold=1.8,
        log_prob_threshold=-0.8,
        no_speech_threshold=0.6,
        vad_filter=False,
    )
    raw = " ".join(seg.text.strip() for seg in segments).strip()
    clean_text = REPEAT_RE.sub(r"\1", raw).strip()

    if clean_text and lang_mode != "en-IN":
        clean_text = convert_mixed_tokens(clean_text, lang_mode)

    selected_code = lang_mode.split("-")[0] if lang_mode not in ("auto", "en-IN") else (info.language or "en")
    has_latin = bool(re.search(r"[A-Za-z]", clean_text))
    has_non_latin = bool(re.search(r"[^\x00-\x7F]", clean_text))

    if has_latin and has_non_latin:
        tag = f"{selected_code} + en"
    elif lang_mode not in ("auto", "en-IN") and info.language != "en":
        tag = f"{selected_code} + en"
    else:
        tag = info.language or selected_code

    return {
        "text": clean_text,
        "language": tag,
    }