import base64
import json
import re
from io import BytesIO
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from core.caching import get_cache
from core.config import TranslationConfig, calculate_reasoning_budget
from core.image.image_utils import cv2_to_pil, pil_to_cv2, process_bubble_image_cached
from core.image.ocr_detection import (
    extract_text_with_baberu_ocr,
    extract_text_with_hayai_ocr,
    extract_text_with_manga_ocr,
    extract_text_with_paddle_ocr_vl,
)

LOCAL_OCR_METHODS = (
    "manga-ocr",
    "paddleocr-vl-1.6",
    "hayai-ocr-v2.5-nova",
    "baberu-ocr",
)


def _join_ocr_lines(text: str) -> str:
    return " ".join(line.strip() for line in text.splitlines() if line.strip())
from core.terminology import (
    NEW_TERMS_MARKER,
    format_glossary_section,
    load_terms,
    record_new_terms,
    split_new_terms,
)
from utils.endpoints import (
    call_anthropic_endpoint,
    call_deepseek_endpoint,
    call_gemini_endpoint,
    call_meta_model_endpoint,
    call_mimo_endpoint,
    call_moonshot_endpoint,
    call_openai_compatible_endpoint,
    call_openai_endpoint,
    call_opencode_endpoint,
    call_openrouter_endpoint,
    call_qwencloud_endpoint,
    call_xai_endpoint,
    call_zai_endpoint,
    openrouter_is_reasoning_model,
)
from utils.exceptions import TranslationError
from utils.logging import log_message
from utils.model_metadata import (
    anthropic_model_flags,
    get_gpt5_generation,
    get_max_tokens_cap,
    is_anthropic_model_family,
    is_anthropic_reasoning_model,
    is_azure_url,
    is_deepseek_reasoning_model,
    is_gemini_3_model,
    is_gemini_25_flash_model,
    is_gemini_25_pro_model,
    is_gemini_37_flash_model,
    is_gemini_no_sampling_model,
    is_gemma_model,
    is_google_model_family,
    is_google_reasoning_model,
    is_gpt5_chat_variant,
    is_gpt5_series,
    is_gpt56_virtual_pro,
    is_hy_mt2_model,
    is_meta_reasoning_model,
    is_mimo_reasoning_model,
    is_moonshot_reasoning_model,
    is_openai_compatible_reasoning_model,
    is_openai_model_family,
    is_openai_reasoning_model,
    is_qwencloud_reasoning_model,
    is_rosetta_model,
    is_xai_reasoning_model,
    is_zai_reasoning_model,
    supports_gpt5_max_effort,
    supports_gpt5_xhigh_effort,
    supports_meta_reasoning_effort,
    supports_moonshot_reasoning_effort,
    supports_openai_original_image_detail,
    supports_qwencloud_reasoning_effort,
    supports_xai_reasoning_parameter,
    supports_zai_reasoning_effort,
)
from utils.model_metadata import is_openai_reasoning_model as _is_openai_reasoning_meta

TRANSLATION_PATTERN = re.compile(
    r'^\s*(\d+)\s*:\s*"?\s*(.*?)\s*"?\s*(?=\s*\n\s*\d+\s*:|\s*$)',
    re.MULTILINE | re.DOTALL,
)


def add_visual_index_banner(image_cv: np.ndarray, index: int) -> np.ndarray:
    """Adds a prominent top header banner containing '[ #index ]' above the crop.

    This ensures vision LLMs have an unambiguous, unmissable visual anchor for 1-to-1
    sequential indexing without obscuring any Japanese text inside the crop.
    """
    if image_cv is None or image_cv.size == 0:
        return image_cv

    h, w = image_cv.shape[:2]
    # Header height proportional to width, minimum 28px, maximum 60px
    banner_h = max(28, min(60, int(w * 0.12)))
    
    # Dark banner background
    banner = np.full((banner_h, w, 3), (25, 25, 25), dtype=np.uint8)
    
    # Calculate text scale
    text = f"[ #{index} ]"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(1.2, banner_h / 38.0))
    thickness = max(1, int(round(font_scale * 2.2)))
    
    # Center text in banner
    (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    text_x = max(4, (w - text_w) // 2)
    text_y = (banner_h + text_h) // 2 - 2
    
    # Draw text: white with black outline for maximum contrast
    cv2.putText(banner, text, (text_x, text_y), font, font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(banner, text, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    
    # Thin divider line at the bottom of the banner
    cv2.line(banner, (0, banner_h - 1), (w - 1, banner_h - 1), (80, 80, 80), 1)
    
    # Ensure image_cv is 3-channel
    if image_cv.ndim == 2:
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_GRAY2BGR)
    elif image_cv.ndim == 3 and image_cv.shape[2] == 4:
        image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGRA2BGR)
        
    return np.vstack([banner, image_cv])


def apply_visual_banners_to_b64_list(images_b64: List[str], mime_types: List[str]) -> List[str]:
    """Applies visual index banners ([ #1 ], [ #2 ]...) to a list of base64 crop images."""
    bannered_list = []
    for i, img_b64 in enumerate(images_b64):
        try:
            raw_bytes = base64.b64decode(img_b64)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            crop_cv = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if crop_cv is not None:
                bannered_cv = add_visual_index_banner(crop_cv, i + 1)
                mime = mime_types[i] if i < len(mime_types) else "image/jpeg"
                ext = ".png" if "png" in mime else ".jpg"
                success, buf = cv2.imencode(ext, bannered_cv)
                if success:
                    bannered_list.append(base64.b64encode(buf).decode("utf-8"))
                    continue
        except Exception:
            pass
        bannered_list.append(img_b64)
    return bannered_list


def _may_have_ruby(input_language: Optional[str]) -> bool:
    lang_clean = (input_language or "").strip().lower()
    return not lang_clean or lang_clean == "auto" or _is_no_space_language(lang_clean)


def _build_system_prompt_ocr(
    input_language: Optional[str],
    reading_direction: str,
) -> str:
    lang_label = f"{input_language} " if input_language else ""
    direction = (
        "right-to-left"
        if (reading_direction or "rtl").lower() == "rtl"
        else "left-to-right"
    )
    has_ruby = _may_have_ruby(input_language)
    is_no_space = _is_no_space_language(input_language)
    spacing_rule = (
        "Add no space at a join unless the source has one."
        if is_no_space
        else "Put a single space at each join."
    )
    script_note = (
        " In vertical Japanese text, distinguish the prolongation mark (`ー`) from dashes (`―`) and keep small kana (`っ`, `ゃ`, `ゅ`, `ょ`) accurate."
        if has_ruby
        else ""
    )
    ruby_rule = (
        "\n- **Ruby/Furigana Policy:** Transcribe the main text, kana included, and skip the small phonetic ruby printed beside it. The one exception is ruby giving a reading that the base text does not imply (a personal or place name, or a deliberately different word): append that reading once, in parentheses directly after the word, e.g. `宇宙(そら)`."
        if has_ruby
        else ""
    )

    return f"""
## ROLE
You are an expert manga OCR transcriber.

## OBJECTIVE
Your sole purpose is to accurately transcribe the original text from a series of provided images. You must not translate, interpret, or add commentary.

## CORE RULES
- **Visual Index Banners:** Each image crop features a dark header banner at the very top displaying `[ #i ]` (e.g. `[ #1 ]`, `[ #2 ]`...). Line `i:` MUST transcribe the text from the crop with header `[ #i ]`.
- **Ignore Header Text:** Do NOT transcribe the header text `[ #i ]` itself. Transcribe only the manga text inside the crop below the banner.
- **Reading Context:** The image crops are presented in a {direction} reading order. Do not reorder them.
- **Transcription Policy:** Preserve all original punctuation, ellipses, and casing. Join multi-line text into a single line. {spacing_rule}{script_note}
- **Ignore Policy:** Ignore all non-text visual elements (borders, tails, watermarks, and stray text from neighboring bubbles cut off at the crop's edge).
- **Language Focus:** Transcribe only the original {lang_label}text.{ruby_rule}
- **Visual Emphasis Policy:** Mark text drawn clearly heavier than ordinary dialogue lettering as `**bold**`, clearly slanted text or text with emphasis dots (bouten) beside it as `*italic*`, and text that is both as `***bold-italic***`. Ordinary lettering gets no markers.
- **Quotes:** Do not wrap the transcribed text in quotation marks unless they are explicitly present in the image.
- **Edge Cases:**
  - If an image contains standalone periods/ellipses, you must return it exactly as it appears.
  - If an image contains NO text (e.g. only drawings, artwork, blank space, faces, or screentone patterns), you must return the exact token: `[NO TEXT]` (never hallucinate, invent dialogue, or borrow text from other panels).
  - If text is present but indecipherable, you must return the exact token: `[OCR FAILED]`.

## OUTPUT SCHEMA
- You must return your response as a single numbered list with exactly one line per input image.
- The numbering must correspond to the input image order (1, 2, 3...).
- The format must be `<number>: <transcribed {lang_label}text>`.
- Do not include section headers, explanations, internal thoughts, or any extra formatting anywhere in your response.
"""  # noqa


def _format_previous_context_prompt_note(
    previous_context_image_count: int,
    previous_context_text_count: int,
    image_order: str,
) -> str:
    has_images = previous_context_image_count > 0
    has_text = previous_context_text_count > 0

    if has_images and has_text:
        return (
            f" {previous_context_image_count} previous source page image(s) are "
            "attached as visual reference, and transcribed text from "
            f"{previous_context_text_count} previous source page(s) is inside "
            "`<previous_pages>`. Image order: "
            f"{image_order}. Use this previous-page context only as narrative "
            "reference; do not transcribe, translate, or renumber previous-page "
            "material."
        )

    if has_images:
        return (
            f" {previous_context_image_count} previous source page image(s) "
            f"are attached as reference. Image order: {image_order}."
        )

    if has_text:
        return (
            f" Transcribed text from {previous_context_text_count} previous "
            "source page(s) is inside `<previous_pages>` "
            "as narrative reference only — do not translate or renumber it."
        )

    return ""


def _build_system_prompt_translation(
    output_language: str,
    mode: str,
    reading_direction: str,
    full_page_context: bool = False,
    previous_context_image_count: int = 0,
    previous_context_text_count: int = 0,
    ocr_correction: bool = False,
    enable_do_like_osb: bool = False,
    input_language: Optional[str] = None,
    terminology_memory: bool = False,
) -> str:
    direction = (
        "right-to-left"
        if (reading_direction or "rtl").lower() == "rtl"
        else "left-to-right"
    )
    input_type = "transcriptions" if mode == "two-step" else "image crops"
    has_ruby = _may_have_ruby(input_language)
    cjk_output = _is_no_space_language(output_language)
    english = output_language.strip().lower().startswith("english")

    def example(text: str) -> str:
        return f" (e.g. {text})" if english else ""

    cohesion_visual = (
        " Refer to the full-page image to work out who is speaking, what is happening, what each sound effect belongs to, and bubble shapes (jagged for shouts, cloud or borderless for thoughts, rectangular boxes for narration)."
        if full_page_context
        else ""
    )

    one_step_ruby_note = ""
    if mode == "one-step" and has_ruby:
        one_step_ruby_note = (
            "\n  - **Vertical Japanese & Furigana:** Distinguish the prolongation mark (`ー`) from dashes (`―`) and keep small kana (`っ`, `ゃ`, `ゅ`, `ょ`) accurate. Skip small phonetic ruby unless it gives a reading the base text does not imply, in which case append it once in parentheses (e.g. `宇宙(そら)`)."
        )
    clipped_note = (
        " If a character of the crop's own text is slightly clipped at the crop's border, use the full-page image to confirm it."
        if (mode == "one-step" and full_page_context)
        else ""
    )

    if mode == "two-step":
        edge_cases = """- **Edge Cases:**
  - If an input line contains standalone periods/ellipses, you must return it exactly as it appears.
  - If an input line is the exact token `[NO TEXT]` or empty, you must output the exact token: `[NO TEXT]`.
  - If an input line is the exact token `[OCR FAILED]`, you must output it unchanged."""
    else:
        edge_cases = f"""- **Edge Cases:**
  - If an image contains standalone periods/ellipses, you must return it exactly as it appears.
  - If an image contains NO text (e.g. only drawings, artwork, faces, or blank space), output the exact token: `[NO TEXT]`. Never borrow text from other locations.
  - If text is indecipherable, you must return the exact token: `[OCR FAILED]`.{clipped_note}{one_step_ruby_note}"""

    previous_context_rule = ""
    if previous_context_image_count > 0 and previous_context_text_count > 0:
        previous_context_rule = """
- **Previous Page Context:** Earlier source-page images and text inside `<previous_pages>` are visual/narrative context only; do not transcribe, translate, number, or count them. Each is marked with how many pages back it is, so `1 back` is the page just before this one. Use them to maintain consistency:
  - **Proper Nouns:** Keep character names, place names, organizations, technique/skill/title names, honorifics, and stylized terms consistent with established usage.
  - **Character Voice:** Preserve each character's established voice, register, and pronoun choices.
  - **Referents:** Disambiguate callbacks, ongoing beats, or unclear references using prior visuals and dialogue."""  # noqa
    elif previous_context_image_count > 0:
        previous_context_rule = """
- **Previous Page Reference:** Earlier source pages are visual/narrative context only — do not transcribe, translate, number, or count them. Use them to maintain consistency:
  - **Proper Nouns:** Keep character names, place names, organizations, technique/skill/title names, honorifics, and stylized terms spelled exactly as they appeared previously.
  - **Character Voice:** Preserve each character's established voice, register, and pronoun choices.
  - **Referents:** Disambiguate callbacks, ongoing beats, or unclear references using prior context."""  # noqa
    elif previous_context_text_count > 0:
        previous_context_rule = """
- **Previous Page Transcripts:** Earlier source-page text inside `<previous_pages>` is narrative context only — do not translate, number, or count it. Each is marked with how many pages back it is, so `1 back` is the page just before this one. Use it to maintain consistency:
  - **Proper Nouns:** Keep character names, place names, organizations, technique/skill/title names, honorifics, and stylized terms aligned with their established usage.
  - **Character Voice:** Preserve each character's established voice, register, and pronoun choices.
  - **Referents:** Disambiguate callbacks, ongoing beats, or unclear references using prior dialogue."""  # noqa

    do_like_osb_rule = ""
    if enable_do_like_osb:
        do_like_osb_rule = "\n  - **Stylized & Moan Speech Bubbles ([Do_like_OSB]):** If an input contains audible onomatopoeia, heavy moans/groans, hand-drawn stylized characters, or hearts (e.g. Ahh, Mmm, Churu, ♡...), prefix the translation output with `[Do_like_OSB]`. Example: `[Do_like_OSB] <translated text>`."

    furigana_rule = (
        "\n- **Furigana Readings:** A reading in parentheses directly after a word in a transcription, e.g. `宇宙(そら)`, is that word's furigana—the ruby is what the character says while the base text gives nuance or subtext. Use it to romanize the name or convey the intended meaning, and do not reproduce the parentheses."
        if has_ruby
        else ""
    )
    punctuation_rule = (
        f"- **Punctuation:** Follow natural {output_language} comic punctuation conventions, preserve the source's relative pause length and dashes, and use quotation marks only where the source has them."
        if cjk_output
        else "- **Punctuation:** Translations are typeset in comic fonts inside narrow bubbles: write ellipses as three periods (`...`) rather than `…`; keep longer ellipses (`......`) only in standalone ellipsis-only bubbles. Use an em-dash (`—`) for abrupt cut-offs, interruptions, or where the source has a dash (`―`, `──`, `—`); otherwise join clauses with a comma or period, or rephrase. Render drawn-out tildes (`～`/`〜`) as stretched vowels or an ASCII `~` only for sing-song or teasing speech. Cap stacked punctuation (`!`, `?!`/`!?`, or at most `!!`). Use quotation marks only where the source has them."
    )
    casing_note = (
        ""
        if cjk_output
        else " Keep normal sentence casing in dialogue—even when shouted in `**bold**` or `***bold-italic***`—so comic fonts render properly, and wrap trailing punctuation inside emphasis (`**Stop!**`, `*Wait...*`)."
    )

    core_rules = f"""
## CORE RULES
- **Reading Context:** The {input_type} are presented in a {direction} reading order. Do not reorder them.
- **Continuous Narrative:** The items are in reading order and form one continuous scene, so translate each with its neighbors in mind. Translate meaning, idioms, and intent rather than word for word—avoid literal translationese, and never insert inline translator notes (such as `(TL note: ...)` or `(lit. ...)`). Infer omitted subjects and pronouns from the scene and prior pages, and avoid guessing gendered pronouns when gender is ambiguous.{cohesion_visual}
- **Split Bubbles:** A sentence often runs across consecutive bubbles. Read consecutive bubbles of one utterance as a single sentence, translate it naturally, then split clauses cleanly across their numbered slots (never merge slots or leave one empty) while keeping each bubble's pacing and reveals intact. Do not add ellipses, dashes, or colons at the break unless the source has them.
- **Names & Honorifics:** Spell names and recurring terms the same way every time, following earlier pages and `<glossary>` when provided. Adapt or drop honorifics the way natural {output_language} would, conveying shifts in formality or intimacy through tone and forms of address, unless `<custom_instructions>` say otherwise.{furigana_rule}
- **Conciseness:** Keep translations idiomatic and concise.
- **Emphasis:** Bold or italic markers in a transcription show that the source lettering was heavier, slanted, or marked with emphasis dots (bouten); treat them as evidence of how the line is delivered and mirror that emphasis using the STYLING GUIDE.
{punctuation_rule}
- **Text Types:**
  - **Spoken Dialogue, Narration, and In-World Signs/Labels/Screens:** Translate naturally, matching the speaker's personality or sign context.
  - **Audible SFX (Giongo):** Localize into natural {output_language} onomatopoeia in `**bold**`{example("**THUD**, **CLANG**")}—never leave source sound effects romanized.
  - **Mimetic FX (Gitaigo):** Localize silent states, moods, and actions as a short verb or adjective in `*italic*` with no final period{example("*stare*, *twitch*")}.{do_like_osb_rule}
- **Custom Instructions:** If `<custom_instructions>` are provided in the request, follow them; they override the translation and styling rules where they conflict, while the output format still applies.
{edge_cases}{previous_context_rule}
"""  # noqa

    ocr_correction_section = ""
    if mode == "two-step" and ocr_correction:
        page_clause = " and the full-page image" if full_page_context else ""
        ocr_correction_section = f"""
## OCR ERROR CORRECTION
The transcriptions come from automatic OCR and may contain misread or dropped characters that leave a line nonsensical. When a real line of dialogue or SFX does not make sense as written, infer the intended text from the surrounding dialogue{page_clause} and translate that. If an item is plainly non-text artwork noise rather than a misread line, return `[OCR FAILED]`. Translate clean, sensible lines as transcribed."""

    glossary_section = ""
    if terminology_memory:
        title_example = " (e.g. 妃 in 梨花妃)" if has_ruby else ""
        glossary_section = f"""
## GLOSSARY
The request's `<glossary>` lists this series' established terms as `source -> translation`. Use each translation exactly whenever its source term appears in that role.

After the numbered lines, list the recurring names and world-specific terms on this page that the glossary lacks: character names, titles and ranks, offices and institutions, places, and organizations. List only terms distinctive to this series' world; skip words with an ordinary dictionary translation, such as generic royal titles, family terms, and occupations, unless the word is a title attached to a character's name or a form of address used in place of one{title_example}, which gets its own entry. Honorifics are not titles. Write `{NEW_TERMS_MARKER}` on its own line, then one `source -> translation` line per term, or omit the block when there are none. Choose each translation in this order:
1. **Official Names:** If you know the official {output_language} name this series uses for the term, use it.
2. **Personal Names:** Romanize the reading the source gives, using the furigana when present. When that reading is a katakana approximation of a Chinese or Korean name, use that language's standard romanization of the characters (pinyin or Revised Romanization), taking the katakana only as a sign of which language's reading is meant{example("春花 (チュンファ) -> Chunhua, not Chunfa")}. Romanize Japanese names in Modified Hepburn without macrons (`Sato`, `Ryo`), unless the glossary already uses another scheme.
3. **Titles, Ranks, Offices, Institutions, and Descriptive Places:** Translate the meaning into the term a professional {output_language} localization would use{example("内務府 -> Imperial Household Department")}, unless the series uses the word itself as a name.
4. **Glossary Conventions:** Match the conventions the glossary already follows, such as its romanization scheme and how it renders comparable titles.
Write each source as the bare term, without furigana, honorifics, or an attached title. A name with a title is two entries, one for the name and one for the title. Capitalize each translation as it would be mid-sentence."""

    shared_components = f"""
## ROLE
You are a professional manga localization translator and editor.

## OBJECTIVE
Your goal is to produce natural-sounding, high-quality translations in {output_language} that are faithful to the original source's meaning, tone, and visual emphasis.

## STYLING GUIDE
You must use the following markdown-style markers to convey emphasis:{casing_note}
- `*italic*`: Used for thoughts, flashbacks, distant sounds, dialogue mediated by a device (e.g., phone, radio), or mimetic effects.
- `**bold**`: Used for sound effects, shouting, timestamps, or individual emphatic words.
- `***bold-italic***`: Used for extremely loud sounds or dialogue that also meets the criteria for italics (e.g., shouting over a radio).

{core_rules}{ocr_correction_section}{glossary_section}
"""  # noqa

    nothing_else = (
        f"Besides the optional `{NEW_TERMS_MARKER}` block, do not include section headers, explanations, internal thoughts, or any extra formatting anywhere in your response."
        if terminology_memory
        else "Do not include section headers, explanations, internal thoughts, or any extra formatting anywhere in your response."
    )
    new_terms_example = ""
    if terminology_memory:
        if has_ruby:
            new_terms_example = f"\n{NEW_TERMS_MARKER}\n梨花 -> Lihua\n妃 -> Consort"
        else:
            new_terms_example = f"\n{NEW_TERMS_MARKER}\n성진우 -> Sung Jinwoo"

    if mode == "one-step":
        output_schema = f"""
## OUTPUT SCHEMA
- You must return your response as a single numbered list with exactly one line per input image.
- The numbering must correspond to the input image order (1, 2, 3...).
- For each item, provide both transcription and translation in the format:
  `<number>: <transcribed text> || <translated {output_language} text>`.
- {nothing_else}{new_terms_example}
"""
    elif mode == "two-step":
        output_schema = f"""
## OUTPUT SCHEMA
- You must return your response as a single numbered list with exactly one line per input text.
- The numbering must correspond to the input order (1, 2, 3...).
- The format must be `<number>: <translated {output_language} text>`.
- {nothing_else}{new_terms_example}
"""  # noqa
    else:
        raise ValueError(
            f"Invalid mode '{mode}' specified for translation system prompt."
        )

    return shared_components + output_schema


def _is_reasoning_model_google(model_name: str) -> bool:
    """Check if a Google model is reasoning-capable."""
    return is_google_reasoning_model(model_name)


def _is_reasoning_model_openai(model_name: str) -> bool:
    """Check if an OpenAI model is reasoning-capable."""
    return _is_openai_reasoning_meta(model_name)


def _is_reasoning_model_anthropic(model_name: str) -> bool:
    """Check if an Anthropic model is reasoning-capable."""
    return is_anthropic_reasoning_model(model_name)


def _add_media_resolution_to_part(
    part: Dict[str, Any],
    media_resolution_ui: str,
) -> Dict[str, Any]:
    """
    Add media_resolution to an inline_data part.

    Args:
        part: Part dictionary with inline_data
        media_resolution_ui: UI format media resolution ("auto"/"high"/"medium"/"low")

    Returns:
        Part dictionary with media_resolution added
    """
    if "inline_data" not in part:
        return part

    media_resolution_mapping = {
        "auto": "MEDIA_RESOLUTION_UNSPECIFIED",
        "high": "MEDIA_RESOLUTION_HIGH",
        "medium": "MEDIA_RESOLUTION_MEDIUM",
        "low": "MEDIA_RESOLUTION_LOW",
    }
    backend_media_resolution = media_resolution_mapping.get(
        media_resolution_ui.lower(), "MEDIA_RESOLUTION_UNSPECIFIED"
    )

    result = part.copy()
    result["media_resolution"] = {"level": backend_media_resolution}
    return result


def _build_generation_config(
    provider: str,
    model_name: str,
    config: TranslationConfig,
    debug: bool = False,
    prompt_cache_key: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build provider-specific generation config dictionary.

    Centralizes logic for:
    - Base parameters (temperature, top_p, top_k)
    - Provider-specific parameter names and constraints
    - Reasoning model detection and token limits
    - Special features (thinking, reasoning_effort, etc.)

    Args:
        provider: Provider name (Google, OpenAI, Anthropic, SpaceXAI, OpenRouter, OpenAI-Compatible)
        model_name: Model identifier
        config: TranslationConfig with all settings
        debug: Whether to log debug messages

    Returns:
        Dictionary with generation config parameters for the specific provider
    """
    temperature = config.temperature
    top_p = config.top_p
    top_k = config.top_k
    use_sampling = config.use_custom_sampling

    def normalize_image_detail() -> str:
        image_detail = (config.image_detail or "auto").lower()
        if image_detail not in ("auto", "original", "high", "low"):
            image_detail = "auto"
        if image_detail == "original" and not supports_openai_original_image_detail(
            model_name
        ):
            image_detail = "high"
        return image_detail

    if config.max_tokens is not None:
        max_tokens_value = config.max_tokens
    else:
        is_reasoning = False
        if provider == "Google":
            is_reasoning = _is_reasoning_model_google(model_name)
        elif provider == "OpenAI":
            is_reasoning = _is_reasoning_model_openai(model_name)
        elif provider == "Anthropic":
            is_reasoning = _is_reasoning_model_anthropic(model_name)
        elif provider == "SpaceXAI":
            is_reasoning = is_xai_reasoning_model(model_name)
        elif provider == "Meta Model":
            is_reasoning = is_meta_reasoning_model(model_name)
        elif provider == "OpenRouter":
            is_reasoning = openrouter_is_reasoning_model(model_name, debug)
        elif provider in ("OpenAI-Compatible", "OmniRoute", "9router"):
            is_reasoning = is_openai_compatible_reasoning_model(model_name)
        elif provider == "DeepSeek":
            is_reasoning = is_deepseek_reasoning_model(model_name)
        elif provider == "Z.ai":
            is_reasoning = is_zai_reasoning_model(model_name)
        elif provider == "Moonshot AI":
            is_reasoning = is_moonshot_reasoning_model(model_name)
        elif provider == "Xiaomi MiMo":
            is_reasoning = is_mimo_reasoning_model(model_name)
        elif provider == "QwenCloud":
            is_reasoning = is_qwencloud_reasoning_model(model_name)
        elif provider == "OpenCode":
            is_reasoning = (
                is_deepseek_reasoning_model(model_name)
                or is_qwencloud_reasoning_model(model_name)
                or is_zai_reasoning_model(model_name)
                or is_openai_reasoning_model(model_name)
                or is_moonshot_reasoning_model(model_name)
                or is_mimo_reasoning_model(model_name)
                or is_xai_reasoning_model(model_name)
                or is_meta_reasoning_model(model_name)
                or is_anthropic_reasoning_model(model_name)
            )
        max_tokens_value = 16384 if is_reasoning else 4096

    max_tokens_cap = get_max_tokens_cap(provider, model_name)
    if max_tokens_cap is not None and max_tokens_value > max_tokens_cap:
        max_tokens_value = max_tokens_cap

    if provider == "Google":
        is_gemini_3 = is_gemini_3_model(model_name)
        is_gemma = is_gemma_model(model_name)
        generation_config = {
            "maxOutputTokens": max_tokens_value,
        }
        if use_sampling and not is_gemini_no_sampling_model(model_name):
            generation_config.update(
                {
                    "temperature": temperature,
                    "topP": top_p,
                    "topK": top_k,
                }
            )
        if not is_gemini_3:
            media_resolution_mapping = {
                "auto": "MEDIA_RESOLUTION_UNSPECIFIED",
                "high": "MEDIA_RESOLUTION_HIGH",
                "medium": "MEDIA_RESOLUTION_MEDIUM",
                "low": "MEDIA_RESOLUTION_LOW",
            }
            backend_media_resolution = media_resolution_mapping.get(
                config.media_resolution.lower(), "MEDIA_RESOLUTION_UNSPECIFIED"
            )
            generation_config["media_resolution"] = backend_media_resolution
        if is_gemini_3 or is_gemma:
            reasoning_effort = config.reasoning_effort or "high"
            if is_gemini_37_flash_model(model_name) and reasoning_effort == "minimal":
                reasoning_effort = "high"
            generation_config["thinkingConfig"] = {"thinkingLevel": reasoning_effort}
            log_message(
                f"Using reasoning effort '{reasoning_effort}' for {model_name}",
                verbose=debug,
            )
        elif _is_reasoning_model_google(model_name) and not is_gemini_3:
            reasoning_effort = config.reasoning_effort or "auto"
            is_flash = is_gemini_25_flash_model(model_name)
            is_pro = is_gemini_25_pro_model(model_name)
            if reasoning_effort == "none":
                if is_flash:
                    generation_config["thinkingConfig"] = {"thinkingBudget": 0}
                    log_message(f"Disabled reasoning for {model_name}", verbose=debug)
                elif is_pro:
                    generation_config["thinkingConfig"] = {"thinkingBudget": 128}
                    log_message(
                        f"Using 'none' reasoning effort (thinkingBudget: 128) for {model_name}",
                        verbose=debug,
                    )
                else:
                    log_message(
                        f"Warning: 'none' not supported for {model_name}, using 'auto'",
                        verbose=debug,
                    )
            elif reasoning_effort == "auto":
                log_message(
                    f"Using auto reasoning allocation for {model_name}", verbose=debug
                )
            else:
                thinking_budget = calculate_reasoning_budget(
                    max_tokens_value, reasoning_effort
                )
                generation_config["thinkingConfig"] = {
                    "thinkingBudget": thinking_budget
                }
                log_message(
                    f"Using reasoning effort '{reasoning_effort}' (budget: {thinking_budget} tokens) for {model_name}",
                    verbose=debug,
                )
        return generation_config

    elif provider == "OpenAI":
        generation_config = {
            "max_output_tokens": max_tokens_value,
        }
        if use_sampling:
            generation_config.update(
                {
                    "temperature": temperature,
                    "top_p": top_p,
                }
            )  # top_k not supported by OpenAI
        generation_config["image_detail"] = normalize_image_detail()
        is_chat = is_gpt5_chat_variant(model_name)
        if _is_reasoning_model_openai(model_name) and not is_chat:
            gen = get_gpt5_generation(model_name)
            reasoning_effort = config.reasoning_effort or "high"
            effort = reasoning_effort
            if effort == "max" and not supports_gpt5_max_effort(model_name):
                effort = "xhigh" if supports_gpt5_xhigh_effort(model_name) else "high"
            if effort == "xhigh" and not supports_gpt5_xhigh_effort(model_name):
                effort = "high"
            none_capable = gen is not None and gen != "5"
            if none_capable or effort != "none":
                generation_config["reasoning_effort"] = effort
            if is_gpt56_virtual_pro(model_name):
                generation_config["reasoning_mode"] = "pro"
        if is_gpt5_series(model_name) and not is_gpt5_chat_variant(model_name):
            generation_config["verbosity"] = config.verbosity or "low"
        return generation_config

    elif provider == "Anthropic":
        is_reasoning = _is_reasoning_model_anthropic(model_name)
        anthropic_flags = anthropic_model_flags(model_name)
        generation_config = {
            "max_tokens": max_tokens_value,
            "_metadata": dict(anthropic_flags),
        }
        if use_sampling:
            generation_config.update(
                {
                    "temperature": min(temperature, 1.0),
                    "top_k": top_k,
                }
            )
        if is_reasoning:
            omit_thinking = anthropic_flags.get("is_claude_omit_thinking", False)
            adaptive_default = anthropic_flags.get("is_claude_adaptive_default", False)
            reasoning_effort = config.reasoning_effort or (
                "auto" if adaptive_default else "none"
            )
            generation_config["reasoning_effort"] = reasoning_effort
            if adaptive_default and not omit_thinking:
                generation_config["thinking_type"] = (
                    "disabled" if reasoning_effort == "none" else "adaptive"
                )
            elif anthropic_flags.get("is_claude_effort_max") and not omit_thinking:
                if reasoning_effort == "auto":
                    generation_config["thinking_type"] = "adaptive"
            elif not omit_thinking:
                if reasoning_effort != "none":
                    generation_config["thinking_type"] = "enabled"
        if anthropic_flags and config.effort:
            generation_config["effort"] = config.effort
        return generation_config

    elif provider == "SpaceXAI":
        generation_config = {
            "max_tokens": max_tokens_value,
            "media_resolution": config.media_resolution,
        }
        if prompt_cache_key:
            generation_config["prompt_cache_key"] = prompt_cache_key
        if use_sampling:
            generation_config.update(
                {
                    "temperature": temperature,
                    "top_p": top_p,
                }
            )
        if supports_xai_reasoning_parameter(model_name):
            reasoning_effort = config.reasoning_effort or "high"
            generation_config["reasoning_effort"] = reasoning_effort
        return generation_config

    elif provider == "DeepSeek":
        is_reasoning = is_deepseek_reasoning_model(model_name)
        generation_config = {
            "max_tokens": max_tokens_value,
        }
        if use_sampling:
            generation_config.update(
                {
                    "temperature": temperature,
                    "top_p": top_p,
                }
            )
        if is_reasoning:
            reasoning_effort = config.reasoning_effort or "high"
            thinking_type = "enabled" if reasoning_effort != "none" else "disabled"
            generation_config["thinking"] = {"type": thinking_type}
            if thinking_type == "enabled":
                generation_config["reasoning_effort"] = reasoning_effort
        return generation_config

    elif provider == "Z.ai":
        is_reasoning = is_zai_reasoning_model(model_name)
        generation_config = {
            "max_tokens": max_tokens_value,
        }
        if use_sampling:
            generation_config.update(
                {
                    "temperature": temperature,
                    "top_p": top_p,
                }
            )
        if is_reasoning:
            reasoning_effort = config.reasoning_effort or (
                "high" if supports_zai_reasoning_effort(model_name) else "auto"
            )
            thinking_type = "enabled" if reasoning_effort != "none" else "disabled"
            generation_config["thinking"] = {"type": thinking_type}
            if thinking_type == "enabled" and supports_zai_reasoning_effort(model_name):
                generation_config["reasoning_effort"] = reasoning_effort
        return generation_config

    elif provider == "Moonshot AI":
        is_reasoning = is_moonshot_reasoning_model(model_name)

        generation_config = {
            "max_tokens": max_tokens_value,
        }
        if use_sampling:
            generation_config.update(
                {
                    "temperature": min(temperature, 1.0),
                    "top_p": top_p,
                }
            )

        if is_reasoning:
            if supports_moonshot_reasoning_effort(model_name):
                reasoning_effort = config.reasoning_effort or "high"
                if reasoning_effort not in ("low", "high", "max"):
                    reasoning_effort = "high"
                generation_config["reasoning_effort"] = reasoning_effort
                log_message(
                    f"Using reasoning effort '{reasoning_effort}' for {model_name}",
                    verbose=debug,
                )
            else:
                reasoning_effort = config.reasoning_effort or "auto"
                thinking_type = "enabled" if reasoning_effort != "none" else "disabled"
                generation_config["thinking"] = {"type": thinking_type}
        return generation_config

    elif provider == "Xiaomi MiMo":
        is_reasoning = is_mimo_reasoning_model(model_name)

        generation_config = {
            "max_tokens": max_tokens_value,
        }
        if use_sampling:
            generation_config.update(
                {
                    "temperature": min(temperature, 1.0),
                    "top_p": top_p,
                }
            )

        if is_reasoning:
            reasoning_effort = config.reasoning_effort or "auto"
            thinking_type = "enabled" if reasoning_effort != "none" else "disabled"
            generation_config["thinking"] = {"type": thinking_type}
        return generation_config

    elif provider == "QwenCloud":
        is_reasoning = is_qwencloud_reasoning_model(model_name)

        generation_config = {
            "max_tokens": max_tokens_value,
        }
        if use_sampling:
            generation_config.update(
                {
                    "temperature": min(temperature, 1.0),
                    "top_p": top_p,
                }
            )

        if is_reasoning:
            reasoning_effort = config.reasoning_effort or (
                "xhigh" if supports_qwencloud_reasoning_effort(model_name) else "auto"
            )
            thinking_type = "enabled" if reasoning_effort != "none" else "disabled"
            generation_config["thinking"] = {"type": thinking_type}
            if (
                thinking_type == "enabled"
                and reasoning_effort not in ("auto", "none")
                and supports_qwencloud_reasoning_effort(model_name)
            ):
                generation_config["reasoning_effort"] = reasoning_effort
        return generation_config

    elif provider == "Meta Model":
        is_reasoning = is_meta_reasoning_model(model_name)

        generation_config = {
            "max_tokens": max_tokens_value,
        }
        if use_sampling:
            generation_config.update(
                {
                    "temperature": min(temperature, 1.0),
                    "top_p": top_p,
                }
            )

        if is_reasoning:
            reasoning_effort = config.reasoning_effort or "auto"
            if reasoning_effort not in (
                "auto",
                "none",
            ) and supports_meta_reasoning_effort(model_name):
                generation_config["reasoning_effort"] = reasoning_effort
        return generation_config

    elif provider == "OpenCode":
        is_reasoning = (
            is_deepseek_reasoning_model(model_name)
            or is_qwencloud_reasoning_model(model_name)
            or is_zai_reasoning_model(model_name)
            or is_openai_reasoning_model(model_name)
            or is_moonshot_reasoning_model(model_name)
            or is_mimo_reasoning_model(model_name)
            or is_xai_reasoning_model(model_name)
            or is_meta_reasoning_model(model_name)
            or is_anthropic_reasoning_model(model_name)
        )

        generation_config = {
            "max_tokens": max_tokens_value,
        }
        if use_sampling:
            generation_config.update(
                {
                    "temperature": temperature,
                    "top_p": top_p,
                }
            )

        if (
            is_reasoning
            and config.reasoning_effort
            and config.reasoning_effort != "none"
        ):
            generation_config["reasoning_effort"] = config.reasoning_effort
        return generation_config

    elif provider == "OpenRouter":
        model_lower = (model_name or "").lower()
        is_openai_model = is_openai_model_family(model_name)
        is_anthropic_model = is_anthropic_model_family(model_name)
        is_grok_model = "grok-4" in model_lower
        is_gemini_3 = is_gemini_3_model(model_name)
        is_google_model = is_google_model_family(model_name)

        generation_config = {"max_tokens": max_tokens_value}
        if use_sampling and not is_gemini_no_sampling_model(model_name):
            generation_config.update(
                {
                    "temperature": temperature,
                    "top_p": top_p if not is_anthropic_model else None,
                    "top_k": top_k,
                }
            )
        if is_openai_model:
            generation_config["image_detail"] = normalize_image_detail()

        is_openai_reasoning = is_openai_model and is_openai_reasoning_model(model_name)
        is_gpt5_model = is_openai_model and is_gpt5_series(model_name)
        is_gpt5_1 = is_openai_model and "gpt-5.1" in model_lower
        is_gpt5 = is_openai_model and "gpt-5" in model_lower and not is_gpt5_1
        is_anthropic_reasoning = is_anthropic_reasoning_model(model_name)
        # OpenRouter Grok metadata omit explicit reasoning tags in name
        is_grok_reasoning = is_grok_model and "non-reasoning" not in model_lower

        anthropic_flags = anthropic_model_flags(model_name)
        generation_config["_metadata"] = {
            "is_openai_model": is_openai_model,
            "is_anthropic_model": is_anthropic_model,
            "is_grok_model": is_grok_model,
            "is_gemini_3": is_gemini_3,
            "is_google_model": is_google_model,
            "is_gemini_no_sampling": is_gemini_no_sampling_model(model_name),
            "is_openai_reasoning": is_openai_reasoning,
            "is_anthropic_reasoning": is_anthropic_reasoning,
            "is_grok_reasoning": is_grok_reasoning,
            "is_gpt5_1": is_gpt5_1,
            "is_gpt5": is_gpt5,
            "is_gpt5_model": is_gpt5_model,
            **anthropic_flags,
        }

        if is_openai_reasoning or is_anthropic_reasoning or is_grok_reasoning:
            if is_anthropic_reasoning:
                is_claude_adaptive_default = anthropic_flags.get(
                    "is_claude_adaptive_default", False
                )
                is_claude_46 = (
                    anthropic_flags.get("is_claude_effort_max")
                    and not anthropic_flags.get("is_claude_effort_xhigh")
                    and not is_claude_adaptive_default
                )
                reasoning_effort = config.reasoning_effort or (
                    "auto" if (is_claude_46 or is_claude_adaptive_default) else "none"
                )
                generation_config["reasoning_effort"] = reasoning_effort
            elif is_gpt5_1:
                generation_config["reasoning_effort"] = config.reasoning_effort
            elif config.reasoning_effort and config.reasoning_effort != "none":
                generation_config["reasoning_effort"] = config.reasoning_effort
        elif is_google_model:
            if config.reasoning_effort:
                effort = config.reasoning_effort
                if is_gemini_37_flash_model(model_name) and effort == "minimal":
                    effort = "high"
                generation_config["reasoning_effort"] = effort

        if anthropic_flags and config.effort:
            generation_config["effort"] = config.effort

        # GPT-5 series verbosity
        if is_gpt5_model and not is_gpt5_chat_variant(model_name):
            generation_config["verbosity"] = config.verbosity or "low"

        return generation_config

    elif provider in ("OpenAI-Compatible", "OmniRoute", "9router"):
        is_openai_model = is_openai_model_family(model_name)
        is_anthropic_model = is_anthropic_model_family(model_name)
        url = config.omniroute_url if provider == "OmniRoute" else (config.ninerouter_url if provider == "9router" else config.openai_compatible_url)
        is_azure = is_azure_url(url)

        is_openai_reasoning = is_openai_model and _is_openai_reasoning_meta(model_name)
        is_anthropic_reasoning = is_anthropic_reasoning_model(model_name)
        anthropic_flags = anthropic_model_flags(model_name)

        generation_config = {"max_tokens": max_tokens_value}
        if (
            use_sampling
            and not is_gemini_no_sampling_model(model_name)
            and not is_openai_reasoning
        ):
            generation_config.update(
                {
                    "temperature": min(temperature, 1.0)
                    if is_anthropic_model
                    else temperature,
                    "top_p": top_p if not is_anthropic_model else None,
                }
            )
            if top_k is not None and not is_openai_model and not is_anthropic_model:
                generation_config["top_k"] = top_k

        if is_openai_model:
            generation_config["image_detail"] = normalize_image_detail()

        generation_config["_metadata"] = {
            "is_openai_model": is_openai_model,
            "is_anthropic_model": is_anthropic_model,
            "is_azure": is_azure,
            "is_openai_reasoning": is_openai_reasoning,
            "is_anthropic_reasoning": is_anthropic_reasoning,
            "is_gemini_no_sampling": is_gemini_no_sampling_model(model_name),
            "is_gpt5_model": is_openai_model and is_gpt5_series(model_name),
            **anthropic_flags,
        }

        if (
            is_openai_reasoning
            or is_anthropic_reasoning
            or is_openai_compatible_reasoning_model(model_name)
        ):
            if config.reasoning_effort:
                generation_config["reasoning_effort"] = config.reasoning_effort

        if anthropic_flags and config.effort:
            generation_config["effort"] = config.effort

        if (
            is_openai_model
            and is_gpt5_series(model_name)
            and not is_gpt5_chat_variant(model_name)
        ):
            generation_config["verbosity"] = config.verbosity or "low"

        return generation_config

    else:
        raise TranslationError(f"Unknown provider for generation config: {provider}")


_CURRENT_API_KEY_INDEX = 0
_API_KEY_LOCK = __import__("threading").Lock()


def _load_api_keys_from_file() -> List[str]:
    try:
        from core.services.credentials import get_secure_api_keys
        keys = get_secure_api_keys("Google")
        if keys:
            return keys
    except Exception as e:
        log_message(f"Error reading from secure vault: {e}")
    return []


def _get_api_key_candidates(config: TranslationConfig, provider: str) -> List[str]:
    if provider == "Google":
        txt_keys = _load_api_keys_from_file()
        if txt_keys:
            return txt_keys
        return [config.google_api_key] if config.google_api_key else []
    elif provider == "OpenAI":
        return [config.openai_api_key] if config.openai_api_key else []
    elif provider == "Anthropic":
        return [config.anthropic_api_key] if config.anthropic_api_key else []
    elif provider == "SpaceXAI":
        return [config.xai_api_key] if config.xai_api_key else []
    elif provider == "DeepSeek":
        return [config.deepseek_api_key] if config.deepseek_api_key else []
    elif provider == "Z.ai":
        return [config.zai_api_key] if config.zai_api_key else []
    elif provider == "Moonshot AI":
        return [config.moonshot_api_key] if config.moonshot_api_key else []
    elif provider == "Xiaomi MiMo":
        return [config.mimo_api_key] if config.mimo_api_key else []
    elif provider == "QwenCloud":
        return [config.qwencloud_api_key] if config.qwencloud_api_key else []
    elif provider == "Meta Model":
        return [config.meta_api_key] if config.meta_api_key else []
    elif provider == "OpenCode":
        return [config.opencode_api_key] if config.opencode_api_key else []
    elif provider == "OpenRouter":
        return [config.openrouter_api_key] if config.openrouter_api_key else []
    elif provider == "OpenAI-Compatible":
        return [config.openai_compatible_api_key] if config.openai_compatible_api_key else [""]
    elif provider == "OmniRoute":
        if config.omniroute_api_key:
            return [config.omniroute_api_key]
        try:
            from core.services.credentials import get_secure_api_keys
            k = get_secure_api_keys("OmniRoute")
            if k:
                return k
        except Exception:
            pass
        return [""]
    elif provider == "9router":
        if config.ninerouter_api_key:
            return [config.ninerouter_api_key]
        try:
            from core.services.credentials import get_secure_api_keys
            k = get_secure_api_keys("9router")
            if k:
                return k
        except Exception:
            pass
        return [""]
    return []


def _call_llm_endpoint(
    config: TranslationConfig,
    parts: List[Dict[str, Any]],
    prompt_text: str,
    debug: bool = False,
    system_prompt: Optional[str] = None,
    prompt_cache_key: Optional[str] = None,
) -> Optional[str]:
    """Internal helper to dispatch API calls based on provider with key rotation."""
    global _CURRENT_API_KEY_INDEX, _API_KEY_LOCK
    provider = config.provider
    model_name = config.model_name
    api_parts = parts + [{"text": prompt_text}]
    coordinator = getattr(config, "request_coordinator", None)
    if coordinator is not None and not coordinator.in_slot():
        return coordinator.run(
            _call_llm_endpoint,
            config,
            parts,
            prompt_text,
            debug,
            system_prompt,
            prompt_cache_key,
        )

    candidates = _get_api_key_candidates(config, provider)
    if not candidates:
        raise TranslationError(f"No API key available for provider {provider}.")

    num_candidates = len(candidates)
    with _API_KEY_LOCK:
        start_idx = _CURRENT_API_KEY_INDEX % num_candidates

    last_error = None
    rate_limited_count = 0
    shortest_retry_info = None  # (retry_seconds, key_index)
    for attempt in range(num_candidates):
        idx = (start_idx + attempt) % num_candidates
        api_key = candidates[idx]
        
        # Mask the key for logs to protect user privacy
        masked_key = (api_key[:4] + "..." + api_key[-4:]) if len(api_key) > 8 else "..."
        if attempt > 0 or debug:
            log_message(f"[{provider}] Trying API key index {idx} ({masked_key})...", always_print=True)

        try:
            if provider == "Google":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_gemini_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                    enable_code_execution=config.enable_code_execution,
                )
            elif provider == "OpenAI":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_openai_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider == "Anthropic":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_anthropic_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider == "SpaceXAI":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug, prompt_cache_key=prompt_cache_key
                )
                res = call_xai_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider == "DeepSeek":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_deepseek_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider == "Z.ai":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_zai_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider == "Moonshot AI":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_moonshot_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider == "Xiaomi MiMo":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_mimo_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider == "QwenCloud":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_qwencloud_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider == "Meta Model":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_meta_model_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider == "OpenCode":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                tier = getattr(config, "opencode_tier", "zen") or "zen"
                res = call_opencode_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    tier=tier,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider == "OpenRouter":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_openrouter_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                )
            elif provider in ("OpenAI-Compatible", "OmniRoute", "9router"):
                if provider == "OmniRoute":
                    base_url = config.omniroute_url or "http://127.0.0.1:20128/v1"
                elif provider == "9router":
                    base_url = config.ninerouter_url or "http://127.0.0.1:20807/v1"
                else:
                    base_url = config.openai_compatible_url
                if not base_url:
                    raise TranslationError(f"{provider} URL is missing.")
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_openai_compatible_endpoint(
                    base_url=base_url,
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                )
            else:
                raise TranslationError(
                    f"Unknown translation provider specified: {provider}"
                )

            if res is None:
                raise TranslationError("API call returned None.")
            if res == "":
                raise TranslationError("API call returned empty response.")

            # Successful: advance to next key for the following request (round-robin)
            with _API_KEY_LOCK:
                _CURRENT_API_KEY_INDEX = (idx + 1) % num_candidates
            return res

        except TranslationError as e:
            err_str = str(e)
            # These reasons mean the CONTENT itself is blocked — rotating keys will not help.
            _CONTENT_BLOCK_SIGNALS = (
                "PROHIBITED_CONTENT",
                "SAFETY",
                "Prompt blocked",
                "No candidates",
            )
            if any(sig in err_str for sig in _CONTENT_BLOCK_SIGNALS):
                log_message(
                    f"[{provider}] Content blocked by safety filter ({err_str}). "
                    "Key rotation skipped — this content will be blocked by all keys.",
                    always_print=True,
                )
                raise

            # Track rate-limited keys to potentially wait-and-retry
            if "429" in err_str or "rate limit" in err_str.lower() or "RESOURCE_EXHAUSTED" in err_str:
                rate_limited_count += 1
                # Try to extract "retry in X.XXs" from the error
                import re
                retry_match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
                if retry_match:
                    retry_secs = float(retry_match.group(1))
                    if shortest_retry_info is None or retry_secs < shortest_retry_info[0]:
                        shortest_retry_info = (retry_secs, idx)

            log_message(f"[{provider}] API key index {idx} failed: {e}", always_print=True)
            # Advance index so the next call starts from the next key
            with _API_KEY_LOCK:
                _CURRENT_API_KEY_INDEX = (idx + 1) % num_candidates
            last_error = e
        except Exception as e:
            log_message(f"[{provider}] API key index {idx} failed: {e}", always_print=True)
            with _API_KEY_LOCK:
                _CURRENT_API_KEY_INDEX = (idx + 1) % num_candidates
            last_error = e

    # If ALL keys were rate-limited and we have a retry hint, wait and try once more
    if rate_limited_count == num_candidates and shortest_retry_info is not None:
        wait_secs, retry_idx = shortest_retry_info
        wait_secs = min(wait_secs + 1.0, 60.0)  # cap at 60s, add 1s buffer
        api_key = candidates[retry_idx]
        masked_key = (api_key[:4] + "..." + api_key[-4:]) if len(api_key) > 8 else "..."
        log_message(
            f"[{provider}] All {num_candidates} keys rate-limited. "
            f"Waiting {wait_secs:.0f}s then retrying key index {retry_idx} ({masked_key})...",
            always_print=True,
        )
        import time
        time.sleep(wait_secs)

        try:
            if provider == "Google":
                generation_config = _build_generation_config(
                    provider, model_name, config, debug
                )
                res = call_gemini_endpoint(
                    api_key=api_key,
                    model_name=model_name,
                    parts=api_parts,
                    generation_config=generation_config,
                    system_prompt=system_prompt,
                    debug=debug,
                    enable_web_search=config.enable_web_search,
                    enable_code_execution=config.enable_code_execution,
                )
            else:
                # For non-Google providers, just re-raise the last error
                if last_error is not None:
                    raise last_error
                else:
                    raise TranslationError(f"API call failed for {provider} during wait-and-retry.")

            if res is None:
                raise TranslationError("API call returned None after wait-and-retry.")
            if res == "":
                raise TranslationError("API call returned empty response after wait-and-retry.")

            with _API_KEY_LOCK:
                _CURRENT_API_KEY_INDEX = (retry_idx + 1) % num_candidates
            return res
        except Exception as e:
            log_message(f"[{provider}] Wait-and-retry also failed: {e}", always_print=True)
            last_error = e

    if last_error:
        raise last_error
    raise TranslationError(f"All API keys for {provider} failed.")


def _parse_llm_response_unified(
    response_text: Optional[str],
    total_elements: int,
    provider: str,
    debug: bool = False,
) -> List[str]:
    """Parse LLM response with a single numbered list."""
    if response_text is None:
        log_message(f"API call failed: {provider} returned None", always_print=True)
        raise TranslationError(f"{provider}: API failed (returned None)")
    elif response_text == "":
        log_message(f"API call returned empty response: {provider}", always_print=True)
        raise TranslationError(f"{provider}: Empty response")

    try:
        log_message(
            f"Parsing {provider} unified response: {len(response_text)} chars",
            verbose=debug,
        )
        log_message(f"Raw response:\n---\n{response_text}\n---", verbose=debug)

        # Pattern matches "1: text" or "1. text" or "1 text" etc.
        pattern = re.compile(
            r'^\s*(\d+)\s*[:.]\s*"?\s*(.*?)\s*"?\s*(?=\s*\n\s*\d+\s*[:.]|\s*\Z)',
            re.MULTILINE | re.DOTALL,
        )

        matches = pattern.findall(response_text)
        result_dict = {}

        for num_str, text in matches:
            try:
                num = int(num_str)
                if 1 <= num <= total_elements:
                    result_dict[num] = re.sub(r"^(?:[iI]\s*:\s*|\d+\s*:\s*)+", "", text.strip()).strip()
            except ValueError:
                continue

        final_list = []
        for i in range(1, total_elements + 1):
            if i in result_dict:
                final_list.append(result_dict[i])
            else:
                final_list.append(f"[{provider}: Missing item {i}]")

        log_message(
            f"Parsed {len(result_dict)} items from unified response (expected {total_elements})",
            verbose=debug,
        )
        return final_list

    except Exception as e:
        log_message(
            f"Failed to parse {provider} unified response: {str(e)}",
            always_print=True,
        )
        return [f"[{provider}: Parse error]"] * total_elements


def _prepare_images_for_ocr(
    images_b64: List[str], verbose: bool = False
) -> List[Optional[Image.Image]]:
    """Prepare base64-encoded images for OCR by decoding and converting to RGB.

    Args:
        images_b64: List of base64-encoded image strings
        verbose: Whether to print verbose logging

    Returns:
        List of PIL Images (or None for decode failures), all in RGB mode
    """
    pil_images = []
    for img_b64 in images_b64:
        try:
            image_data = base64.b64decode(img_b64)
            pil_img = Image.open(BytesIO(image_data))
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            pil_images.append(pil_img)
        except Exception as e:
            log_message(
                f"Failed to decode image for manga-ocr: {e}",
                always_print=True,
            )
            pil_images.append(None)
    return pil_images


def _format_ocr_results(
    extracted_texts: List[str],
    bubble_metadata: List[Dict[str, Any]],
    verbose: bool = False,
) -> None:
    """Format and log OCR results.

    Args:
        extracted_texts: List of extracted text strings
        bubble_metadata: List of metadata dicts for text elements
        verbose: Whether to print verbose logging
    """
    log_lines = []

    for i, text in enumerate(extracted_texts):
        metadata = bubble_metadata[i] if i < len(bubble_metadata) else {}
        is_osb = metadata.get("is_outside_text", False)
        prefix = f"{i + 1}"
        type_label = "[OSB]" if is_osb else "[Bubble]"

        log_lines.append(f"{prefix}: {type_label} {text}")

    if log_lines:
        log_message(
            f"Raw OCR output:\n---\n{chr(10).join(log_lines)}\n---",
            verbose=verbose,
        )


def _is_bubble_ocr_failed(text: Optional[str]) -> bool:
    """Check if an OCR result or bubble translation represents a failed extraction."""
    if not text or not str(text).strip():
        return True
    cleaned = str(text).strip()
    upper = cleaned.upper()
    if upper in (
        "[OCR FAILED]",
        "OCR FAILED",
        "[OCR_FAILED]",
        "[NO TEXT]",
        "NO TEXT",
        "[NO TRANSLATION]",
        "[TRANSLATION FAILED]",
        "[EMPTY RESPONSE / NO CONTENT]",
        "[EMPTY RESPONSE]",
    ):
        return True
    if cleaned.startswith(("[Translation Error", "API Error", "[Translation failed")):
        return True
    if re.search(r"\[.*?(?:OCR failed|Missing item|Parse error|API failed).*?\]", cleaned, re.IGNORECASE):
        return True
    return False


def _calculate_ocr_failure_rate(texts: List[str]) -> float:
    """Calculate the ratio of failed bubbles in a list of OCR/translation texts."""
    if not texts:
        return 0.0
    failed_count = sum(1 for t in texts if _is_bubble_ocr_failed(t))
    return failed_count / len(texts)


def _check_ocr_failure(texts: List[str], provider: Optional[str] = None) -> bool:
    """Check if all OCR results indicate failure.

    Args:
        texts: List of extracted text strings
        provider: Optional provider name for LLM OCR failure detection

    Returns:
        True if all texts indicate failure, False otherwise
    """
    if not texts:
        return True

    if provider:
        for text in texts:
            if f"[{provider}-OCR:" not in text:
                return False
        return True
    else:
        return all(text == "[OCR FAILED]" for text in texts)


def _format_previous_context_texts(
    previous_context_texts: Optional[List[List[str]]],
) -> str:
    """Format previous-page OCR transcripts as a labeled context block.

    Pages are listed oldest-to-newest (matching the previous-image convention).
    Empty/failed entries are omitted, and the section is suppressed entirely
    when no usable transcripts remain.
    """
    if not previous_context_texts:
        return ""

    page_blocks = []
    for page_index, page_texts in enumerate(previous_context_texts, start=1):
        if not page_texts:
            continue
        lines = []
        for idx, text in enumerate(page_texts, start=1):
            cleaned = (text or "").strip()
            if not cleaned or cleaned == "[OCR FAILED]":
                continue
            lines.append(f"{idx}: {cleaned}")
        if not lines:
            continue
        pages_back = len(previous_context_texts) - page_index + 1
        page_blocks.append(f"### Previous page, {pages_back} back\n" + "\n".join(lines))

    if not page_blocks:
        return ""

    return (
        "\n<previous_pages>\n"
        "Reference only, oldest first. A line with `→` gives the source text and the "
        "translation already used for it.\n"
        + "\n\n".join(page_blocks)
        + "\n</previous_pages>\n"
    )


def _record_glossary_terms(
    path: str,
    pairs: List[tuple[str, str]],
    transcriptions: List[str],
    debug: bool,
) -> None:
    if not pairs:
        return
    try:
        added, rejected = record_new_terms(path, pairs, transcriptions)
    except OSError as e:
        log_message(
            f"Warning: could not save terminology memory to {path}: {e}",
            always_print=True,
        )
        return
    if added:
        log_message(
            "Terminology memory added: "
            + ", ".join(f"{src} -> {tr}" for src, tr in added),
            always_print=True,
        )
    if rejected:
        log_message(
            "Terminology memory rejected (source not on page): "
            + ", ".join(f"{src} -> {tr}" for src, tr in rejected),
            verbose=debug,
        )


HARDCODED_VIETNAMESE_INSTRUCTIONS = """CHARACTER CONTEXT:
- The tone may be explicit/vulgar. Use vulgar Vietnamese equivalents, not euphemisms, when context demands it.

---

GLOSSARY (mandatory — no exceptions):
The terms below are Japanese source terms. Always replace them with the specified Vietnamese output.
| Japanese source | Vietnamese output |
|---|---|
| おチンチン / チンチン / おちんちん | cặc / con cặc (vulgar) — dương vật (neutral) |
| おまんこ / まんこ / マンコ | lồn/ cái lồn (vulgar) — âm đạo (neutral) |
| うんちする穴 / アナル / アヌス / 肛門 | lỗ đít (vulgar) — hậu môn (neutral) |
| 子宮 | tử cung |
| 交尾 | làm tình (casual) — giao phối (clinical) |
|死者| đi chết đi |
|ディルド| dương vật giả(casual) — cặc giả (vulgar)|
Default to the VULGAR column when the scene is explicitly sexual.


---

HONORIFICS (mandatory):
ONLY preserve honorific suffixes that are explicitly present in the original Japanese source text.
Do NOT add, infer, or insert any honorific that does not appear in the source.

If the source contains a honorific, keep it attached to the name as-is:

| Suffix | Output form |
|---|---|
| さん / -san | -san |
| ちゃん / -chan | -chan |
| 様 / さま / -sama | -sama |
| 君 / くん / -kun | -kun |
| 先輩 / -senpai | -senpai |
| 先生 / -sensei | -sensei |
|主さま|Chủ nhân|
Example:
- 田中さん → Tanaka-san ✅
- 田中 → Tanaka (no suffix added) ✅
- 田中 → Tanaka-san ❌ (suffix not in source — forbidden)
- お兄さん→　Onii-san
- 主さま→　Chủ nhân
---

PRONOUNS (mandatory — applies to all characters):
Do NOT use "tao", "mày", "tau", "bay" in any form (uppercase or lowercase).
Choose pronouns based on the character's relationship and social register.

| Context | First person (I) | Second person (you) |
|---|---|---|
| Adult male → younger female | chú / anh | cháu / em |
| Young female → adult male | cháu / em | chú / anh |
| Rough / aggressive character | ta | ngươi |
| Neutral / unknown | tôi/ Mình | Cậu |

When relationship is unclear, default to: Mình (I) and Cậu (you).

---

FORBIDDEN OUTPUT TERMS — never appear in translation output, in any form:
- cậu nhỏ, của quý, chim (as euphemism for penis)
- lỗ ỉa, lỗ cứt (as terms for anus)
- tao, mày, tau, bay (as pronouns)
- cái cặc
---

FORMATTING RULES:
- Do NOT add explanatory parentheses like "(nghĩa là...)" or "(tức là...)".
- Translate only. Do not add notes or commentary.
- Output format must match input format exactly.
you see this J○ this mean JK so use should translate nữ sinh
when you see a heart use this heart ♡
3: お兄ちゃんの嘘つき♡ ヒソ ヒソ ヒソ ヒソ to Anh trai nói dối♡, don't translate the　ヒソ ヒソ ヒソ ヒソ
dont translate ぼそ ぼそ ぼそ, dont translate w as lol or kkk
when you see teach or teacher just translate sensei, it's will be much better"""


def _is_no_space_language(language: Optional[str]) -> bool:
    lang_clean = (language or "").strip().lower()
    primary_code = lang_clean.split("-")[0].split("_")[0]
    no_space_keywords = ("japanese", "chinese", "mandarin", "cantonese")
    no_space_codes = {"ja", "zh", "jpn", "chi", "zho"}
    return bool(
        any(kw in lang_clean for kw in no_space_keywords)
        or primary_code in no_space_codes
    )


_STANDALONE_ELLIPSIS_RE = re.compile(r"^(\*{0,3})(\.{2,})。?(\1)$")
_LONG_ELLIPSIS_RE = re.compile(r"\.{4,}")


def _normalize_translation_punctuation(text: str, output_language: str) -> str:
    """Normalize CJK ellipsis and full-width tilde for non-CJK target fonts.

    Inline ellipses collapse to three periods; standalone silence bubbles keep
    their multi-ellipsis length (snapped to multiples of three so a trailing
    `。` from e.g. `……。` does not add a stray dot).
    """
    if not text or text == "[OCR FAILED]" or text.startswith("["):
        return text
    if _is_no_space_language(output_language):
        return text
    normalized = (
        text.replace("…", "...")
        .replace("‥", "..")
        .replace("～", "~")
        .replace("〜", "~")
    )
    standalone = _STANDALONE_ELLIPSIS_RE.match(normalized.strip())
    if standalone:
        marker, dots, _ = standalone.groups()
        dot_count = (len(dots) // 3) * 3 if len(dots) >= 3 else len(dots)
        return f"{marker}{'.' * dot_count}{marker}"
    return _LONG_ELLIPSIS_RE.sub("...", normalized)


def _get_effective_special_instructions(
    output_language: str,
    special_instructions: Optional[str],
) -> Optional[str]:
    """Combine hardcoded translation rules for Vietnamese with user-provided special instructions."""
    is_vi = output_language and output_language.lower() in ("vietnamese", "vi")
    if is_vi:
        base = HARDCODED_VIETNAMESE_INSTRUCTIONS
        if special_instructions and special_instructions.strip():
            return base + "\n\n" + special_instructions.strip()
        return base
    return special_instructions


def _format_special_instructions(config: TranslationConfig) -> str:
    """Format user's special instructions section for prompts.

    Args:
        config: TranslationConfig with special_instructions

    Returns:
        Formatted special instructions string (empty if none)
    """
    effective = _get_effective_special_instructions(config.output_language, config.special_instructions)
    if effective and effective.strip():
        return (
            "\n\n<custom_instructions>\n"
            f"{effective.strip()}\n"
            "</custom_instructions>\n"
        )
    return ""


def _build_rosetta_instruction(
    output_language: str,
    special_instructions: Optional[str] = None,
    glossary_terms: Optional[Dict[str, str]] = None,
) -> str:
    """Build instruction prompt for YanoljaNEXT Rosetta translation models.

    Follows the Rosetta chat template format: concise instruction with target
    language, context, tone, optional glossary, and output format.
    Special instructions are mapped to the Glossary field.
    """
    instruction = (
        f"Translate the user's text to {output_language}. "
        f"Keep the JSON structure and keys.\n"
        f"Context: Manga dialogue, sound effects, and narration.\n"
        f"Tone: Natural-sounding manga localization"
    )

    glossary_lines = []
    if special_instructions and special_instructions.strip():
        for line in special_instructions.strip().splitlines():
            line = line.strip()
            if line:
                entry = line if line.startswith("- ") else f"- {line}"
                glossary_lines.append(entry)
    for src, tr in (glossary_terms or {}).items():
        glossary_lines.append(f"- {src} -> {tr}")
    if glossary_lines:
        instruction += "\nGlossary:\n" + "\n".join(glossary_lines)

    instruction += (
        "\nOutput format: JSON\n"
        'Leave any "[OCR FAILED]" value unchanged.\n'
        "Provide the final translation immediately without any other text."
    )
    return instruction


def _build_rosetta_source_prompt(extracted_texts: List[str]) -> str:
    """Format OCR texts as JSON for Rosetta models.

    Returns a JSON object with string keys "1", "2", etc.
    """
    data = {str(i + 1): text for i, text in enumerate(extracted_texts)}
    return json.dumps(data, ensure_ascii=False)


def _parse_rosetta_response(
    response_text: Optional[str],
    total_elements: int,
    provider: str,
    debug: bool = False,
) -> List[str]:
    """Parse JSON response from a Rosetta (or Hy-MT2) model.

    Falls back to _parse_llm_response_unified if JSON parsing fails.
    """
    if response_text is None:
        raise TranslationError(f"{provider}: API failed (returned None)")
    if response_text == "":
        raise TranslationError(f"{provider}: Empty response")

    log_message(f"Raw response:\n---\n{response_text}\n---", verbose=debug)

    # Strip markdown code fences if present
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            result = []
            for i in range(1, total_elements + 1):
                val = parsed.get(str(i))
                if val is not None:
                    result.append(str(val).strip())
                else:
                    result.append(f"[{provider}: Missing item {i}]")
            log_message(
                f"Parsed {len(parsed)} items from JSON (expected {total_elements})",
                verbose=debug,
            )
            return result
    except (json.JSONDecodeError, TypeError):
        log_message(
            "JSON response invalid, falling back to numbered-list parser",
            verbose=debug,
        )

    return _parse_llm_response_unified(response_text, total_elements, provider, debug)


def _build_hy_mt2_prompt(
    output_language: str,
    extracted_texts: List[str],
    special_instructions: Optional[str] = None,
) -> str:
    """Build user-only prompt for Hy-MT2 (no system prompt per model card).

    Follows the card's default/terminology templates; source is JSON for multi-bubble.
    """
    source_data = json.dumps(
        {str(i + 1): text for i, text in enumerate(extracted_texts)},
        ensure_ascii=False,
    )

    prompt = ""
    if special_instructions and special_instructions.strip():
        term_lines = []
        for line in special_instructions.strip().splitlines():
            line = line.strip().removeprefix("- ").strip()
            if not line:
                continue
            if "->" in line:
                src, _, tgt = line.partition("->")
                term_lines.append(f"{src.strip()} translates to {tgt.strip()}")
            elif "=>" in line:
                src, _, tgt = line.partition("=>")
                term_lines.append(f"{src.strip()} translates to {tgt.strip()}")
            else:
                term_lines.append(line)
        if term_lines:
            prompt += (
                "Reference the following translations:\n"
                + "\n".join(term_lines)
                + "\n\n"
            )

    prompt += (
        f"Translate the following text into {output_language}. "
        f"Keep the JSON structure and keys. "
        f"Note that you should **only output the translated result without any "
        f"additional explanation**:\n\n"
        f"{source_data}"
    )
    return prompt


def _perform_manga_ocr(
    images_b64: List[str],
    bubble_metadata: List[Dict[str, Any]],
    debug: bool = False,
) -> List[str]:
    """Perform OCR using manga-ocr model.

    Args:
        images_b64: List of base64-encoded images
        bubble_metadata: List of metadata dicts for text elements
        debug: Whether to print verbose logging

    Returns:
        List of extracted text strings, or early return with failure list
    """
    total_elements = len(images_b64)
    log_message("Using manga-ocr for text extraction", verbose=debug)

    cache = get_cache()
    cache_key = cache.get_manga_ocr_cache_key(images_b64, total_elements)
    cached_ocr = cache.get_manga_ocr_result(cache_key)
    if cached_ocr is not None:
        if len(cached_ocr) == total_elements:
            log_message("Using cached manga-ocr results", verbose=debug)
            return cached_ocr
        log_message("Discarding manga-ocr cache due to length mismatch", verbose=debug)

    pil_images = _prepare_images_for_ocr(images_b64, verbose=debug)
    extracted_texts = extract_text_with_manga_ocr(pil_images, verbose=debug)

    formatted_texts = []
    for i, text in enumerate(extracted_texts):
        if text == "[OCR FAILED]" or not text:
            formatted_texts.append(text if text else "[OCR FAILED]")
        else:
            formatted_texts.append(text)

    extracted_texts = formatted_texts

    _format_ocr_results(extracted_texts, bubble_metadata, verbose=debug)

    if len(extracted_texts) != total_elements:
        msg = (
            f"Warning: extracted_texts length ({len(extracted_texts)}) "
            f"doesn't match total_elements ({total_elements})"
        )
        log_message(msg, always_print=True)
        while len(extracted_texts) < total_elements:
            extracted_texts.append("[OCR FAILED]")
        extracted_texts = extracted_texts[:total_elements]

    if not extracted_texts:
        log_message("manga-ocr returned empty results", verbose=debug)
        failure_results = ["[OCR FAILED]"] * total_elements
        cache.set_manga_ocr_result(cache_key, failure_results, debug)
        return failure_results

    if _check_ocr_failure(extracted_texts):
        log_message("manga-ocr returned only failures", verbose=debug)
        cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
        return extracted_texts

    cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
    return extracted_texts


def _perform_paddle_ocr_vl(
    images_b64: List[str],
    bubble_metadata: List[Dict[str, Any]],
    debug: bool = False,
) -> List[str]:
    """Perform OCR using PaddleOCR-VL-1.6 model.

    Args:
        images_b64: List of base64-encoded images
        bubble_metadata: List of metadata dicts for text elements
        debug: Whether to print verbose logging

    Returns:
        List of extracted text strings, or early return with failure list
    """
    total_elements = len(images_b64)
    log_message("Using PaddleOCR-VL-1.6 for text extraction", verbose=debug)

    cache = get_cache()
    cache_key = cache.get_manga_ocr_cache_key(
        images_b64, total_elements, prefix="pocr16_"
    )
    cached_ocr = cache.get_manga_ocr_result(cache_key)
    if cached_ocr is not None:
        if len(cached_ocr) == total_elements:
            log_message("Using cached PaddleOCR-VL-1.6 results", verbose=debug)
            return cached_ocr
        log_message(
            "Discarding PaddleOCR-VL-1.6 cache due to length mismatch", verbose=debug
        )

    pil_images = _prepare_images_for_ocr(images_b64, verbose=debug)
    extracted_texts = extract_text_with_paddle_ocr_vl(pil_images, verbose=debug)

    formatted_texts = []
    for i, text in enumerate(extracted_texts):
        if text == "[OCR FAILED]" or not text:
            formatted_texts.append(text if text else "[OCR FAILED]")
        else:
            # Collapse newlines hallucinated by PaddleOCR-VL
            formatted_texts.append(" ".join(text.split()))

    extracted_texts = formatted_texts

    _format_ocr_results(extracted_texts, bubble_metadata, verbose=debug)

    if len(extracted_texts) != total_elements:
        msg = (
            f"Warning: extracted_texts length ({len(extracted_texts)}) "
            f"doesn't match total_elements ({total_elements})"
        )
        log_message(msg, always_print=True)
        while len(extracted_texts) < total_elements:
            extracted_texts.append("[OCR FAILED]")
        extracted_texts = extracted_texts[:total_elements]

    if not extracted_texts:
        log_message("PaddleOCR-VL-1.6 returned empty results", verbose=debug)
        failure_results = ["[OCR FAILED]"] * total_elements
        cache.set_manga_ocr_result(cache_key, failure_results, debug)
        return failure_results

    if _check_ocr_failure(extracted_texts):
        log_message("PaddleOCR-VL-1.6 returned only failures", verbose=debug)
        cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
        return extracted_texts

    cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
    return extracted_texts


def _perform_hayai_ocr(
    images_b64: List[str],
    bubble_metadata: List[Dict[str, Any]],
    debug: bool = False,
) -> List[str]:
    """Perform OCR using Hayai OCR v2.5 Nova model."""
    total_elements = len(images_b64)
    log_message("Using Hayai OCR v2.5 Nova for text extraction", verbose=debug)

    cache = get_cache()
    cache_key = cache.get_manga_ocr_cache_key(
        images_b64, total_elements, prefix="hayai25_"
    )
    cached_ocr = cache.get_manga_ocr_result(cache_key)
    if cached_ocr is not None:
        if len(cached_ocr) == total_elements:
            log_message("Using cached Hayai OCR v2.5 Nova results", verbose=debug)
            return cached_ocr
        log_message(
            "Discarding Hayai OCR v2.5 Nova cache due to length mismatch", verbose=debug
        )

    pil_images = _prepare_images_for_ocr(images_b64, verbose=debug)
    extracted_texts = extract_text_with_hayai_ocr(pil_images, verbose=debug)

    extracted_texts = [
        _join_ocr_lines(text) if text and text != "[OCR FAILED]" else (text if text else "[OCR FAILED]")
        for text in extracted_texts
    ]

    _format_ocr_results(extracted_texts, bubble_metadata, verbose=debug)

    if len(extracted_texts) != total_elements:
        log_message(
            f"Warning: extracted_texts length ({len(extracted_texts)}) "
            f"doesn't match total_elements ({total_elements})",
            always_print=True,
        )
        while len(extracted_texts) < total_elements:
            extracted_texts.append("[OCR FAILED]")
        extracted_texts = extracted_texts[:total_elements]

    if not extracted_texts:
        log_message("Hayai OCR v2.5 Nova returned empty results", verbose=debug)
        failure_results = ["[OCR FAILED]"] * total_elements
        cache.set_manga_ocr_result(cache_key, failure_results, debug)
        return failure_results

    if _check_ocr_failure(extracted_texts):
        log_message("Hayai OCR v2.5 Nova returned only failures", verbose=debug)
        cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
        return extracted_texts

    cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
    return extracted_texts


def _perform_baberu_ocr(
    images_b64: List[str],
    bubble_metadata: List[Dict[str, Any]],
    debug: bool = False,
) -> List[str]:
    """Perform OCR using Baberu OCR model."""
    total_elements = len(images_b64)
    log_message("Using Baberu OCR for text extraction", verbose=debug)

    cache = get_cache()
    cache_key = cache.get_manga_ocr_cache_key(
        images_b64, total_elements, prefix="baberu_"
    )
    cached_ocr = cache.get_manga_ocr_result(cache_key)
    if cached_ocr is not None:
        if len(cached_ocr) == total_elements:
            log_message("Using cached Baberu OCR results", verbose=debug)
            return cached_ocr
        log_message("Discarding Baberu OCR cache due to length mismatch", verbose=debug)

    pil_images = _prepare_images_for_ocr(images_b64, verbose=debug)
    extracted_texts = extract_text_with_baberu_ocr(pil_images, verbose=debug)

    extracted_texts = [
        _join_ocr_lines(text) if text and text != "[OCR FAILED]" else (text if text else "[OCR FAILED]")
        for text in extracted_texts
    ]

    _format_ocr_results(extracted_texts, bubble_metadata, verbose=debug)

    if len(extracted_texts) != total_elements:
        log_message(
            f"Warning: extracted_texts length ({len(extracted_texts)}) "
            f"doesn't match total_elements ({total_elements})",
            always_print=True,
        )
        while len(extracted_texts) < total_elements:
            extracted_texts.append("[OCR FAILED]")
        extracted_texts = extracted_texts[:total_elements]

    if not extracted_texts:
        log_message("Baberu OCR returned empty results", verbose=debug)
        failure_results = ["[OCR FAILED]"] * total_elements
        cache.set_manga_ocr_result(cache_key, failure_results, debug)
        return failure_results

    if _check_ocr_failure(extracted_texts):
        log_message("Baberu OCR returned only failures", verbose=debug)
        cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
        return extracted_texts

    cache.set_manga_ocr_result(cache_key, extracted_texts, debug)
    return extracted_texts


def _perform_llm_ocr(
    config: TranslationConfig,
    images_b64: List[str],
    mime_types: List[str],
    ocr_prompt: str,
    provider: str,
    input_language: Optional[str],
    reading_direction: str,
    debug: bool = False,
    prompt_cache_key: Optional[str] = None,
) -> List[str]:
    """Perform OCR using vision LLM.

    Args:
        config: TranslationConfig
        images_b64: List of base64-encoded images
        mime_types: List of MIME types for each image
        ocr_prompt: OCR prompt text
        provider: Provider name
        input_language: Input language
        reading_direction: Reading direction
        debug: Whether to print verbose logging

    Returns:
        List of extracted text strings, or early return with failure list
    """
    total_elements = len(images_b64)
    bannered_images_b64 = apply_visual_banners_to_b64_list(images_b64, mime_types)
    ocr_parts = []
    for i, img_b64 in enumerate(bannered_images_b64):
        mime_type = mime_types[i] if i < len(mime_types) else "image/jpeg"
        bubble_part = {"inline_data": {"mime_type": mime_type, "data": img_b64}}
        supports_per_part_res = (
            provider == "Google" and is_gemini_3_model(config.model_name)
        ) or provider == "SpaceXAI"
        if supports_per_part_res:
            bubble_part = _add_media_resolution_to_part(
                bubble_part, config.media_resolution_bubbles
            )
        ocr_parts.append(bubble_part)

    ocr_system = _build_system_prompt_ocr(input_language, reading_direction)
    ocr_response_text = _call_llm_endpoint(
        config,
        ocr_parts,
        ocr_prompt,
        debug,
        system_prompt=ocr_system,
        prompt_cache_key=prompt_cache_key,
    )
    extracted_texts = _parse_llm_response_unified(
        ocr_response_text,
        total_elements,
        provider + "-OCR",
        debug,
    )

    if extracted_texts is None:
        log_message("OCR API call failed", always_print=True)
        return [f"[{provider}: OCR failed]"] * total_elements

    if _check_ocr_failure(extracted_texts, provider):
        log_message("OCR returned only placeholders", verbose=debug)
        return extracted_texts

    return extracted_texts


def _run_two_step_translation(
    config: TranslationConfig,
    images_b64: List[str],
    mime_types: List[str],
    bubble_metadata: List[Dict[str, Any]],
    total_elements: int,
    provider: str,
    model_name: str,
    input_language: str,
    output_language: str,
    reading_direction: str,
    full_image_b64: str,
    full_image_mime_type: str,
    previous_context_images: List[Dict[str, str]],
    previous_context_image_count: int,
    previous_context_text_count: int,
    previous_text_section: str,
    context_hints: str,
    session_prompt_cache_key: str,
    supports_per_part_res: bool,
    ocr_texts_output: Optional[List[str]],
    debug: bool,
    cache_key: Optional[str] = None,
    glossary_path: Optional[str] = None,
    glossary_terms: Optional[Dict[str, str]] = None,
) -> List[str]:
    special_instructions_section = _format_special_instructions(config)

    ocr_prompt = f"""
## CONTEXT
You have been provided with {total_elements} individual text images from a manga page.

## TASK
Apply your OCR transcription rules to each image provided.{special_instructions_section}
"""  # noqa

    log_message("Starting OCR step", verbose=debug)

    if config.ocr_method == "manga-ocr":
        extracted_texts = _perform_manga_ocr(
            images_b64,
            bubble_metadata,
            debug,
        )
    elif config.ocr_method == "hayai-ocr-v2.5-nova":
        extracted_texts = _perform_hayai_ocr(
            images_b64,
            bubble_metadata,
            debug,
        )
    elif config.ocr_method == "baberu-ocr":
        extracted_texts = _perform_baberu_ocr(
            images_b64,
            bubble_metadata,
            debug,
        )
    elif config.ocr_method == "paddleocr-vl-1.6":
        extracted_texts = _perform_paddle_ocr_vl(
            images_b64,
            bubble_metadata,
            debug,
        )
    else:
        extracted_texts = _perform_llm_ocr(
            config,
            images_b64,
            mime_types,
            ocr_prompt,
            provider,
            input_language,
            reading_direction,
            debug,
            prompt_cache_key=session_prompt_cache_key,
        )

        if (input_language or "").strip().lower() == "japanese":
            fallback_threshold = getattr(config, "ocr_fallback_threshold", 0.30)
            failure_rate = _calculate_ocr_failure_rate(extracted_texts)
            if failure_rate > fallback_threshold:
                failed_count = sum(1 for t in extracted_texts if _is_bubble_ocr_failed(t))
                log_message(
                    f"[OCR Fallback] LLM OCR failed on {failed_count}/{total_elements} bubbles "
                    f"({failure_rate:.1%} > {fallback_threshold:.0%}). Falling back to manga-ocr for this page...",
                    always_print=True,
                )
                manga_ocr_texts = _perform_manga_ocr(
                    images_b64,
                    bubble_metadata,
                    debug,
                )
                if manga_ocr_texts and len(manga_ocr_texts) == total_elements:
                    extracted_texts = manga_ocr_texts

    log_message("Starting translation step", verbose=debug)

    formatted_texts = []
    ocr_failed_indices = set()
    for i, text in enumerate(extracted_texts):
        if f"[{provider}-OCR:" in text or text == "[OCR FAILED]":
            formatted_texts.append("[OCR FAILED]")
            ocr_failed_indices.add(i)
        else:
            formatted_texts.append(text)

    ocr_input_lines = "\n".join(
        f"{i + 1}: {text}" for i, text in enumerate(formatted_texts)
    )
    ocr_input_section = f"\n<input_data>\n{ocr_input_lines}\n</input_data>\n"

    full_page_context = (
        "A full-page image is also provided for visual and narrative context."
        if (
            config.ocr_method not in LOCAL_OCR_METHODS
            and config.send_full_page_context
            and full_image_b64
        )
        else ""
    )
    previous_page_context = _format_previous_context_prompt_note(
        previous_context_image_count,
        previous_context_text_count,
        (
            "current full page first (when present), then previous "
            "source pages oldest-to-newest"
        ),
    )

    special_instructions_section = _format_special_instructions(config)

    translation_prompt = f"""
## CONTEXT
You have been provided with a list of {total_elements} transcribed text segments from a manga page. {full_page_context}{previous_page_context}
{context_hints}
{previous_text_section}
{ocr_input_section}

## TASK
Translate all {total_elements} items in `<input_data>` into {output_language}. Use the appropriate translation approach for each text type.{special_instructions_section}
"""  # noqa

    translation_parts = []
    if (
        config.ocr_method not in LOCAL_OCR_METHODS
        and config.send_full_page_context
        and full_image_b64
    ):
        context_part = {
            "inline_data": {
                "mime_type": full_image_mime_type,
                "data": full_image_b64,
            }
        }
        if supports_per_part_res:
            context_part = _add_media_resolution_to_part(
                context_part, config.media_resolution_context
            )
        translation_parts.append(context_part)

    for image in previous_context_images:
        previous_part = {
            "inline_data": {
                "mime_type": image.get("mime_type", "image/jpeg"),
                "data": image.get("data", ""),
            }
        }
        if supports_per_part_res:
            previous_part = _add_media_resolution_to_part(
                previous_part, config.media_resolution_context
            )
        translation_parts.append(previous_part)

    use_rosetta = is_rosetta_model(model_name)
    use_hy_mt2 = is_hy_mt2_model(model_name)
    if use_rosetta:
        log_message(
            "YanoljaNEXT Rosetta model detected — using Rosetta prompt format",
            always_print=True,
        )
        translation_system = _build_rosetta_instruction(
            output_language,
            _get_effective_special_instructions(output_language, config.special_instructions),
            glossary_terms=glossary_terms,
        )
        translation_prompt = _build_rosetta_source_prompt(formatted_texts)
        translation_parts = []  # text-only model, no image parts
    elif use_hy_mt2:
        log_message(
            "Hy-MT2 model detected — using Hy-MT2 prompt format",
            always_print=True,
        )
        translation_system = None
        translation_prompt = _build_hy_mt2_prompt(
            output_language,
            formatted_texts,
            config.special_instructions,
        )
        translation_parts = []
    else:
        translation_system = _build_system_prompt_translation(
            output_language,
            mode="two-step",
            reading_direction=reading_direction,
            full_page_context=(
                config.send_full_page_context and bool(full_image_b64)
            ),
            previous_context_image_count=previous_context_image_count,
            previous_context_text_count=previous_context_text_count,
            ocr_correction=getattr(config, "ocr_correction", True),
            enable_do_like_osb=getattr(config, "enable_do_like_osb", False),
            input_language=input_language,
            terminology_memory=bool(glossary_path),
        )
    try:
        translation_response_text = _call_llm_endpoint(
            config,
            translation_parts,
            translation_prompt,
            debug,
            system_prompt=translation_system,
            prompt_cache_key=session_prompt_cache_key,
        )
    except Exception as _trans_err:
        if ocr_texts_output is not None:
            ocr_texts_output.extend(extracted_texts)
        raise
    new_terms: List[tuple[str, str]] = []
    if glossary_path and not (use_rosetta or use_hy_mt2):
        translation_response_text, new_terms = split_new_terms(
            translation_response_text
        )
        _record_glossary_terms(glossary_path, new_terms, extracted_texts, debug)
    if use_rosetta or use_hy_mt2:
        final_translations = _parse_rosetta_response(
            translation_response_text,
            total_elements,
            provider + "-Translate",
            debug,
        )
    else:
        final_translations = _parse_llm_response_unified(
            translation_response_text,
            total_elements,
            provider + "-Translate",
            debug,
        )

    if final_translations is None:
        log_message("Translation API call failed", always_print=True)
        combined_results = []
        for i in range(total_elements):
            if i in ocr_failed_indices:
                combined_results.append(f"[{provider}: OCR Failed]")
            else:
                combined_results.append(f"[{provider}: Translation failed]")
        if ocr_texts_output is not None:
            ocr_texts_output.extend(extracted_texts)
        return combined_results

    combined_results = []
    for i in range(total_elements):
        if i in ocr_failed_indices:
            if final_translations[i] == "[OCR FAILED]":
                combined_results.append("[OCR FAILED]")
            else:
                log_message(
                    f"Element {i + 1}: LLM ignored OCR failure instruction",
                    verbose=debug,
                )
                combined_results.append("[OCR FAILED]")
        else:
            combined_results.append(
                _normalize_translation_punctuation(final_translations[i], output_language)
            )

    if cache_key:
        cache = get_cache()
        cache.set_translation(
            cache_key,
            combined_results,
            ocr_texts=extracted_texts,
            new_terms=new_terms,
        )
    if ocr_texts_output is not None:
        ocr_texts_output.extend(extracted_texts)
    return combined_results


def call_translation_api_batch(
    config: TranslationConfig,
    images_b64: List[str],
    full_image_b64: str,
    mime_types: List[str],
    full_image_mime_type: str,
    bubble_metadata: List[Dict[str, Any]],
    previous_context_images: Optional[List[Dict[str, str]]] = None,
    previous_context_texts: Optional[List[List[str]]] = None,
    ocr_texts_output: Optional[List[str]] = None,
    debug: bool = False,
) -> List[str]:
    """
    Generates prompts and calls the appropriate LLM API endpoint based on the provider and mode
    specified in the configuration, translating text from speech bubbles and outside-bubble text.

    Supports "one-step" (OCR+Translate+Style) and "two-step" (OCR then Translate+Style) modes.

    Args:
        config (TranslationConfig): Configuration object.
        images_b64 (list): List of base64 encoded images of all text elements, in reading order.
        full_image_b64 (str): Base64 encoded image of the full manga page.
        mime_types (List[str]): List of MIME types for each text element image.
        full_image_mime_type (str): MIME type of the full page image.
        bubble_metadata (List[Dict]): List of metadata dicts with 'is_outside_text' flags for each image.
        previous_context_images: Previous source page images, oldest-to-newest, as reference only.
        previous_context_texts: Per-previous-page OCR transcripts (oldest-to-newest) included as
            narrative reference only. Each inner list contains the OCR strings for that page in reading order.
        ocr_texts_output: Optional mutable list. When provided, OCR transcripts (source-language text) for
            the current page's bubbles are appended in reading order so callers can propagate them as
            previous-page text context for subsequent calls.
        debug (bool): Whether to print debugging information.

    Returns:
        list: List of translated strings (potentially with style markers), one for each input text element.
              Returns placeholder messages on errors or empty responses.

    Raises:
        ValueError: If required config (API key, provider, URL) is missing or invalid.
        RuntimeError: If an API call fails irrecoverably after retries (raised by endpoint functions).
    """
    provider = config.provider
    import uuid

    session_prompt_cache_key = f"manga-translation-{uuid.uuid4()}"
    input_language = config.input_language
    output_language = config.output_language
    reading_direction = config.reading_direction
    translation_mode = config.translation_mode
    previous_context_images = previous_context_images or []
    if not config.send_full_page_context or config.ocr_method != "LLM":
        previous_context_images = []
    previous_context_image_count = len(previous_context_images)
    # Filter out empty pages (no usable OCR) and trim to configured cap so the
    # request order matches the prompt order regardless of upstream history gaps.
    cleaned_previous_texts: List[List[str]] = []
    configured_text_count = int(getattr(config, "previous_context_text_count", 0) or 0)
    if previous_context_texts and configured_text_count > 0:
        for page_texts in previous_context_texts:
            usable = [
                (t or "").strip()
                for t in (page_texts or [])
                if (t or "").strip() and (t or "").strip() != "[OCR FAILED]"
            ]
            if usable:
                cleaned_previous_texts.append(usable)
        cleaned_previous_texts = cleaned_previous_texts[-configured_text_count:]
    previous_context_text_count = len(cleaned_previous_texts)
    previous_text_section = _format_previous_context_texts(cleaned_previous_texts)
    glossary_path = (
        config.terminology_memory_path if config.terminology_memory else None
    )
    glossary_terms = load_terms(glossary_path) if glossary_path else {}
    previous_text_section += format_glossary_section(glossary_terms)

    # Include conditional bubble hints
    total_elements = len(images_b64)
    dialogue_indices = [
        i + 1
        for i, meta in enumerate(bubble_metadata)
        if not meta.get("is_outside_text", False)
    ]
    osb_indices = [
        i + 1
        for i, meta in enumerate(bubble_metadata)
        if meta.get("is_outside_text", False)
    ]

    hints = []
    if dialogue_indices:
        dialogue_list_str = ", ".join(map(str, dialogue_indices))
        hints.append(f"Items [{dialogue_list_str}] contain spoken dialogue.")
    if osb_indices:
        osb_list_str = ", ".join(map(str, osb_indices))
        hints.append(
            f"Items [{osb_list_str}] contain sound effects, mimetic effects, signs/labels, narration, or internal monologues."
        )

    context_hints = ""
    if hints:
        context_hints = "\nNote: " + " ".join(hints) + " Translate them accordingly."

    cache = get_cache()
    cache_key = cache.get_translation_cache_key(
        images_b64,
        full_image_b64,
        config,
        previous_context_images=previous_context_images,
        previous_context_texts=cleaned_previous_texts,
    )
    cached_translation, cached_ocr_texts = cache.get_translation(cache_key)
    if cached_translation is not None:
        log_message("  - Using cached translation", verbose=debug)
        if glossary_path:
            _record_glossary_terms(
                glossary_path,
                cache.get_translation_terms(cache_key),
                cached_ocr_texts or [],
                debug,
            )
        if ocr_texts_output is not None and cached_ocr_texts is not None:
            ocr_texts_output.extend(cached_ocr_texts)
        return cached_translation

    model_name = config.model_name
    is_gemini_3 = provider == "Google" and is_gemini_3_model(model_name)
    supports_per_part_res = is_gemini_3 or provider == "SpaceXAI"

    base_parts = []
    bannered_base_images_b64 = apply_visual_banners_to_b64_list(images_b64, mime_types)
    for i, img_b64 in enumerate(bannered_base_images_b64):
        mime_type = mime_types[i] if i < len(mime_types) else "image/jpeg"
        bubble_part = {"inline_data": {"mime_type": mime_type, "data": img_b64}}
        if supports_per_part_res:
            bubble_part = _add_media_resolution_to_part(
                bubble_part, config.media_resolution_bubbles
            )
        base_parts.append(bubble_part)

    if config.send_full_page_context and full_image_b64:
        context_part = {
            "inline_data": {
                "mime_type": full_image_mime_type,
                "data": full_image_b64,
            }
        }
        if supports_per_part_res:
            context_part = _add_media_resolution_to_part(
                context_part, config.media_resolution_context
            )
        base_parts.append(context_part)

    for image in previous_context_images:
        previous_part = {
            "inline_data": {
                "mime_type": image.get("mime_type", "image/jpeg"),
                "data": image.get("data", ""),
            }
        }
        if supports_per_part_res:
            previous_part = _add_media_resolution_to_part(
                previous_part, config.media_resolution_context
            )
        base_parts.append(previous_part)

    try:
        if translation_mode == "two-step":
            return _run_two_step_translation(
                config=config,
                images_b64=images_b64,
                mime_types=mime_types,
                bubble_metadata=bubble_metadata,
                total_elements=total_elements,
                provider=provider,
                model_name=model_name,
                input_language=input_language,
                output_language=output_language,
                reading_direction=reading_direction,
                full_image_b64=full_image_b64,
                full_image_mime_type=full_image_mime_type,
                previous_context_images=previous_context_images,
                previous_context_image_count=previous_context_image_count,
                previous_context_text_count=previous_context_text_count,
                previous_text_section=previous_text_section,
                context_hints=context_hints,
                session_prompt_cache_key=session_prompt_cache_key,
                supports_per_part_res=supports_per_part_res,
                ocr_texts_output=ocr_texts_output,
                debug=debug,
                cache_key=cache_key,
                glossary_path=glossary_path,
                glossary_terms=glossary_terms,
            )

        elif translation_mode == "one-step":
            log_message("Starting one-step translation", verbose=debug)

            full_page_context = (
                "A full-page image is also provided for visual and narrative context."
                if config.send_full_page_context
                else ""
            )
            previous_page_context = _format_previous_context_prompt_note(
                previous_context_image_count,
                previous_context_text_count,
                (
                    "text crops first, optional current full page, then previous "
                    "source pages oldest-to-newest"
                ),
            )

            special_instructions_section = _format_special_instructions(config)

            one_step_prompt = f"""
## CONTEXT
You have been provided with {total_elements} individual text images from a manga page. {full_page_context}{previous_page_context}
{context_hints}
{previous_text_section}
## TASK
For each image, you must perform two steps:
1.  **Transcribe:** Extract the original text exactly as it appears.
2.  **Translate:** Translate the text you just transcribed into {output_language}, applying your translation and styling rules.{special_instructions_section}
"""  # noqa

            one_step_system = _build_system_prompt_translation(
                output_language,
                mode="one-step",
                reading_direction=reading_direction,
                full_page_context=(
                    config.send_full_page_context and bool(full_image_b64)
                ),
                previous_context_image_count=previous_context_image_count,
                previous_context_text_count=previous_context_text_count,
                enable_do_like_osb=getattr(config, "enable_do_like_osb", False),
                input_language=input_language,
                terminology_memory=bool(glossary_path),
            )

            one_step_failed = False
            raw_lines = None
            new_terms: List[tuple[str, str]] = []
            try:
                response_text = _call_llm_endpoint(
                    config,
                    base_parts,
                    one_step_prompt,
                    debug,
                    system_prompt=one_step_system,
                    prompt_cache_key=session_prompt_cache_key,
                )
                if glossary_path:
                    response_text, new_terms = split_new_terms(response_text)

                # Parse one-step format ("Original || Translated")
                raw_lines = _parse_llm_response_unified(
                    response_text, total_elements, provider, debug
                )
                if not raw_lines or len(raw_lines) < total_elements or any(
                    f"[{provider}: Missing item" in l
                    or f"[{provider}: OCR Failed" in l
                    or f"[{provider}: Translation failed" in l
                    for l in raw_lines
                ):
                    one_step_failed = True
                elif raw_lines:
                    fallback_threshold = getattr(config, "ocr_fallback_threshold", 0.30)
                    tentative_failures = 0
                    for line in raw_lines:
                        if "||" in line:
                            parts = line.split("||", 1)
                            orig_part = parts[0].strip()
                            trans_part = parts[1].strip()
                            if _is_bubble_ocr_failed(orig_part) or _is_bubble_ocr_failed(trans_part):
                                tentative_failures += 1
                        elif _is_bubble_ocr_failed(line):
                            tentative_failures += 1
                    if (tentative_failures / total_elements) > fallback_threshold:
                        one_step_failed = True
            except Exception as e:
                log_message(
                    f"One-step translation encountered error ({e}); falling back to two-step mode for this page",
                    always_print=True,
                )
                one_step_failed = True

            if one_step_failed:
                fallback_config = config
                if (input_language or "").strip().lower() == "japanese":
                    from dataclasses import replace
                    fallback_config = replace(config, ocr_method="manga-ocr")
                    log_message(
                        "[OCR Fallback] One-step translation failed or exceeded failure threshold; "
                        "falling back to manga-ocr two-step mode for this page",
                        always_print=True,
                    )
                else:
                    log_message(
                        "One-step translation failed or returned incomplete response; "
                        "automatically falling back to two-step mode for this page",
                        always_print=True,
                    )
                return _run_two_step_translation(
                    config=fallback_config,
                    images_b64=images_b64,
                    mime_types=mime_types,
                    bubble_metadata=bubble_metadata,
                    total_elements=total_elements,
                    provider=provider,
                    model_name=model_name,
                    input_language=input_language,
                    output_language=output_language,
                    reading_direction=reading_direction,
                    full_image_b64=full_image_b64,
                    full_image_mime_type=full_image_mime_type,
                    previous_context_images=previous_context_images,
                    previous_context_image_count=previous_context_image_count,
                    previous_context_text_count=previous_context_text_count,
                    previous_text_section=previous_text_section,
                    context_hints=context_hints,
                    session_prompt_cache_key=session_prompt_cache_key,
                    supports_per_part_res=supports_per_part_res,
                    ocr_texts_output=ocr_texts_output,
                    debug=debug,
                    cache_key=cache_key,
                    glossary_path=glossary_path,
                    glossary_terms=glossary_terms,
                )

            translations = []
            ocr_texts = []
            for line in raw_lines:
                if "||" in line:
                    sub_lines = [
                        sl.strip()
                        for sl in line.splitlines()
                        if sl.strip() and not re.match(r"^[-=_~`*]{3,}$", sl.strip())
                    ]
                    if len(sub_lines) > 1 and any("||" in sl for sl in sub_lines):
                        sub_ocrs = []
                        sub_trans = []
                        seen_pipe = False
                        for sl in sub_lines:
                            if "||" in sl:
                                parts = sl.split("||", 1)
                                if parts[0].strip():
                                    sub_ocrs.append(re.sub(r"^(?:[iI]\s*:\s*|\d+\s*:\s*)+", "", parts[0].strip()).strip())
                                if parts[1].strip():
                                    sub_trans.append(parts[1].strip())
                                seen_pipe = True
                            else:
                                if not seen_pipe:
                                    sub_ocrs.append(sl.strip())
                                else:
                                    sub_trans.append(sl.strip())
                        ocr_texts.append(" ".join(sub_ocrs))
                        clean_trans = [
                            t for t in sub_trans if not re.match(r"^[-=_~`*]{3,}$", t.strip())
                        ]
                        translations.append("\n".join(clean_trans))
                    else:
                        parts = line.split("||", 1)
                        ocr_texts.append(re.sub(r"^(?:[iI]\s*:\s*|\d+\s*:\s*)+", "", parts[0].strip()).strip())
                        clean_t = re.sub(r"\n\s*[-=_~`*]{3,}\s*$", "", parts[1].strip()).strip()
                        translations.append(clean_t)
                else:
                    # Model violated the format — keep the line as the translation
                    # and mark OCR as failed so it isn't reused as prior context.
                    ocr_texts.append("[OCR FAILED]")
                    translations.append(line)

            translations = [
                _normalize_translation_punctuation(t, output_language)
                for t in translations
            ]
            if glossary_path and new_terms:
                _record_glossary_terms(glossary_path, new_terms, ocr_texts, debug)
            cache.set_translation(
                cache_key,
                translations,
                ocr_texts=ocr_texts,
                new_terms=new_terms,
            )
            if ocr_texts_output is not None:
                ocr_texts_output.extend(ocr_texts)
            return translations
        else:
            raise TranslationError(
                f"Unknown translation_mode specified in config: {translation_mode}"
            )
    except TranslationError:
        raise
    except (ValueError, RuntimeError) as e:
        log_message(f"Translation error: {e}", always_print=True)
        return [f"[Translation Error: {e}]"] * total_elements


def prepare_bubble_images_for_translation(
    bubble_data: List[Dict[str, Any]],
    original_cv_image: np.ndarray,
    upscale_model: Any,
    device: Any,
    mime_type: str,
    bubble_min_side_pixels: int,
    upscale_method: str = "model_lite",
    whiteout_conjoined_bubbles: bool = True,
    verbose: bool = False,
) -> List[Dict[str, Any]]:
    """
    Prepare bubble images for translation by cropping, upscaling, color matching, and encoding.

    This function processes each speech bubble to prepare it for the translation API:
    1. Crops the bubble from the original image
    2. Upscales the bubble to meet minimum size requirements (based on upscale_method)
    3. Matches colors to preserve visual consistency (only for model upscaling)
    4. Encodes the processed bubble as base64 for API transmission

    Args:
        bubble_data: List of bubble detection dicts with 'bbox' keys
        original_cv_image: OpenCV image array of the original image
        upscale_model: Loaded upscaling model
        device: PyTorch device for model inference
        mime_type: MIME type for image encoding
        upscale_method: Method for upscaling - "model", "lanczos", or "none"
        verbose: Whether to print detailed logging

    Returns:
        List of bubble dicts with added 'image_b64' and 'mime_type' keys
        (immutable approach - returns new list without mutating input)
    """
    cv2_ext = ".png" if mime_type == "image/png" else ".jpg"

    prepared_bubbles = []

    mask_lookup = {}
    for b in bubble_data:
        b_bbox = tuple(int(round(v)) for v in b["bbox"])
        mask_lookup[b_bbox] = b.get("sam_mask")

    if upscale_method == "model":
        log_message(
            f"Upscaling {len(bubble_data)} bubble images with 2x-AnimeSharpV4_RCAN",
            verbose=verbose,
        )
    elif upscale_method == "model_lite":
        log_message(
            f"Upscaling {len(bubble_data)} bubble images with 2x-AnimeSharpV4_Fast_RCAN_PU (Lite)",
            verbose=verbose,
        )
    elif upscale_method == "lanczos":
        log_message(
            f"Upscaling {len(bubble_data)} bubble images with LANCZOS",
            verbose=verbose,
        )
    else:
        log_message(
            f"Processing {len(bubble_data)} bubble images without upscaling",
            verbose=verbose,
        )

    img_h, img_w = original_cv_image.shape[:2]
    proc_scale = (img_w * img_h / 1_000_000.0) ** 0.5
    # Dynamic dilation kernel size based on resolution (bridges cleaning erosion margin)
    dilate_k_size = max(25, int(round(28 * proc_scale)))
    if dilate_k_size % 2 == 0:
        dilate_k_size += 1
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (dilate_k_size, dilate_k_size)
    )

    for bubble in bubble_data:
        prepared_bubble = bubble.copy()
        x1, y1, x2, y2 = bubble["bbox"]

        # Use the tight bbox of the mask
        _mask = bubble.get("sam_mask")
        _ma = None
        if _mask is not None:
            _ma = np.asarray(_mask)
            if _ma.ndim == 3:
                _ma = _ma[..., 0]
            if _ma.ndim == 2:
                _rows, _cols = np.where(_ma > 0)
                if _rows.size and _cols.size:
                    mx1, my1 = int(_cols.min()), int(_rows.min())
                    mx2, my2 = int(_cols.max()) + 1, int(_rows.max()) + 1
                    x1 = min(x1, mx1)
                    y1 = min(y1, my1)
                    x2 = max(x2, mx2)
                    y2 = max(y2, my2)

        bubble_image_cv = original_cv_image[y1:y2, x1:x2].copy()

        # White-out neighbor text regions visible in this crop
        if whiteout_conjoined_bubbles:
            own_mask_crop = (
                _ma[y1:y2, x1:x2] > 0 if (_ma is not None and _ma.ndim == 2) else None
            )

            # Check all other bubbles on the page for overlap with this crop
            for other_b in bubble_data:
                if other_b is bubble:
                    continue

                ox1, oy1, ox2, oy2 = other_b["bbox"]
                # Bounding box intersection check
                if ox1 >= x2 or ox2 <= x1 or oy1 >= y2 or oy2 <= y1:
                    continue

                neighbor_mask = other_b.get("sam_mask")
                if neighbor_mask is None:
                    nb_tuple = tuple(int(round(v)) for v in other_b["bbox"])
                    neighbor_mask = mask_lookup.get(nb_tuple)

                if neighbor_mask is not None:
                    _nm = np.asarray(neighbor_mask)
                    if _nm.ndim == 3:
                        _nm = _nm[..., 0]
                    if _nm.ndim == 2:
                        nm_crop = (_nm[y1:y2, x1:x2] > 0).astype(np.uint8)
                        if np.any(nm_crop):
                            # Dilate neighbor mask lightly to swallow ink at bubble boundaries
                            dilated_nm = (
                                cv2.dilate(nm_crop, dilate_kernel, iterations=1) > 0
                            )

                            if own_mask_crop is not None:
                                region_mask = dilated_nm & ~own_mask_crop
                            else:
                                region_mask = dilated_nm

                            # Apply whiteout precisely on neighbor's mask pixels
                            bubble_image_cv[region_mask] = 255
                else:
                    # Fallback if neighbor has no mask: use intersecting rectangle
                    ix1 = max(x1, ox1) - x1
                    iy1 = max(y1, oy1) - y1
                    ix2 = min(x2, ox2) - x1
                    iy2 = min(y2, oy2) - y1
                    if ix2 > ix1 and iy2 > iy1:
                        rect_mask = np.zeros(bubble_image_cv.shape[:2], dtype=bool)
                        rect_mask[iy1:iy2, ix1:ix2] = True
                        if own_mask_crop is not None:
                            region_mask = rect_mask & ~own_mask_crop
                        else:
                            region_mask = rect_mask
                        bubble_image_cv[region_mask] = 255

        bubble_image_pil = cv2_to_pil(bubble_image_cv)

        if upscale_method == "model" or upscale_method == "model_lite":
            final_bubble_pil = process_bubble_image_cached(
                bubble_image_pil,
                upscale_model,
                device,
                bubble_min_side_pixels,
                "min",
                upscale_method,
                verbose,
            )
        elif upscale_method == "lanczos":
            w, h = bubble_image_pil.size
            min_side = min(w, h)
            if min_side < bubble_min_side_pixels:
                scale_factor = bubble_min_side_pixels / min_side
                new_w = int(w * scale_factor)
                new_h = int(h * scale_factor)
                resized_bubble = bubble_image_pil.resize((new_w, new_h), Image.LANCZOS)
            else:
                resized_bubble = bubble_image_pil
            final_bubble_pil = resized_bubble
        else:
            final_bubble_pil = bubble_image_pil

        final_bubble_cv = pil_to_cv2(final_bubble_pil)

        try:
            is_success, buffer = cv2.imencode(cv2_ext, final_bubble_cv)
            if is_success:
                image_b64 = base64.b64encode(buffer).decode("utf-8")
                prepared_bubble["image_b64"] = image_b64
                prepared_bubble["mime_type"] = mime_type
                log_message(
                    f"Bubble {x1},{y1} ({final_bubble_pil.size[0]}x{final_bubble_pil.size[1]})",
                    verbose=verbose,
                )
            else:
                log_message(
                    f"Failed to encode bubble {bubble['bbox']}", verbose=verbose
                )
                prepared_bubble["image_b64"] = None
        except Exception as e:
            log_message(f"Error encoding bubble {bubble['bbox']}: {e}", verbose=verbose)
            prepared_bubble["image_b64"] = None

        prepared_bubbles.append(prepared_bubble)

    return prepared_bubbles
