import os
# Potentially needed for older versions of PyTorch and WhisperX
# os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import torch
import whisperx
from openai import OpenAI

import re
from pathlib import Path
from tqdm import tqdm
import difflib
import pandas as pd
from dotenv import load_dotenv

from util import normalize_text, tokenize_text, load_pfstar

tqdm.pandas()
load_dotenv()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = os.getenv("MODEL_ID", "KBLab/kb-whisper-large")
ALIGN_MODEL_ID = os.getenv("ALIGN_MODEL_ID", "KBLab/wav2vec2-large-voxrex-swedish")
DATA_PATH = os.getenv("DATA_PATH", "./")
OUTPUT_FILE = os.getenv("OUTPUT_FILE", "tutor_results.csv")

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "")

def assess_reading(audio_path, reference_text):
    try:
        audio = whisperx.load_audio(audio_path)
    except Exception as e:
        print(f"Failed to load audio {audio_path}: {str(e)}")
        predicted_text = ""
        error_list = []
    else:
        predicted_text = transcribe(audio)

        ref_words_raw = tokenize_text(reference_text)
        pred_words_raw = tokenize_text(predicted_text)

        ref_words_norm = [normalize_text(w) for w in ref_words_raw]
        pred_words_norm = [normalize_text(w) for w in pred_words_raw]

        if ref_words_norm == pred_words_norm:
            feedback = generate_feedback(
                reference_text,
                predicted_text,
                error_list=[]
            )
            return {
                "wav_path": audio_path,
                "reference_text": reference_text,
                "predicted_text": predicted_text,
                "errors": [],
                "feedback": feedback
            }

        alignment_scores = compute_alignment(reference_text, audio)
        text_differences = compute_differences(ref_words_norm, pred_words_norm)

        error_list = classify_errors(
            ref_words_raw,
            pred_words_raw,
            alignment_scores,
            text_differences
        )
        
    feedback = generate_feedback(
        reference_text,
        predicted_text,
        error_list
    )

    return {
        "wav_path": audio_path,
        "reference_text": reference_text,
        "predicted_text": predicted_text,
        "errors": error_list,
        "feedback": feedback
    }


def transcribe(audio):
    try:
        result = model.transcribe(
            audio,
            batch_size=1
        )
    except Exception as e:
        print(f"Transcription failed: {str(e)}")
        return ""
    else:
        predicted_text = " ".join(seg["text"] for seg in result["segments"])
        return predicted_text


def compute_alignment(reference_text, audio):
    duration = len(audio) / 16_000
    reference_segment = [{
        "text": reference_text,
        "start": 0.0,
        "end": duration
    }]

    try:
        alignment_result = whisperx.align(
            reference_segment,
            align_model,
            metadata,
            audio,
            device=DEVICE,
            return_char_alignments=False
        )
    except Exception as e:
        print(f"Alignment failed: {str(e)}")
        return None
    else:
        alignment_scores = [
            word_info["score"]
            for segment in alignment_result["segments"]
            for word_info in segment["words"]
        ]

        return alignment_scores


def compute_differences(
        reference_words, 
        predicted_words,
    ):
    matcher = difflib.SequenceMatcher(
        None,
        reference_words,
        predicted_words,
        autojunk=False
    )

    differences = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        differences.append({
            "tag": tag,
            "ref_start": i1,
            "ref_end": i2,
            "pred_start": j1,
            "pred_end": j2,
            "ref_words": reference_words[i1:i2],
            "pred_words": predicted_words[j1:j2]
        })

    return differences


def classify_errors(
        reference_words,
        predicted_words,
        alignment_scores, 
        text_differences):
    errors = []

    for diff in text_differences:
        tag = diff["tag"]
        ref_start, ref_end = diff["ref_start"], diff["ref_end"]
        pred_start, pred_end = diff["pred_start"], diff["pred_end"]
        ref_words_norm = diff["ref_words"]
        pred_words_norm = diff["pred_words"]

        if tag == "equal":
            for i in range(ref_start, ref_end):
                score = alignment_scores[i] if i < len(alignment_scores) else 0.0
                if score < 0.4:
                    errors.append({
                        "ref_word": reference_words[i],
                        "pred_word": reference_words[i],
                        "type": "felaktigt uttal",
                        "confidence": round(score, 3)
                    })

        elif tag == "delete":
            for i in range(ref_start, ref_end):
                errors.append({
                    "ref_word": reference_words[i],
                    "pred_word": "<inget ord>",
                    "type": "missat ord",
                    "confidence": 0.0
                })

        elif tag == "replace":
            ref_len = ref_end - ref_start
            pred_len = pred_end - pred_start
            n = max(ref_len, pred_len)

            for k in range(n):
                if ref_start + k < ref_end:
                    ref_token = ref_words_norm[k]
                    score = alignment_scores[ref_start + k] if (ref_start + k) < len(alignment_scores) else 0.0
                else:
                    ref_token = None

                if pred_start + k < pred_end:
                    pred_token = pred_words_norm[k]
                else:
                    pred_token = None

                if ref_token and pred_token:
                    similarity = difflib.SequenceMatcher(
                        None,
                        ref_token,
                        pred_token
                    ).ratio()

                    if similarity >= 0.7:
                        error_type = "felaktigt uttal"
                    else:
                        error_type = "annat ord"

                    errors.append({
                        "ref_word": reference_words[ref_start + k],
                        "pred_word": predicted_words[pred_start + k],
                        "type": error_type,
                        "confidence": round(score, 3)
                    })

                elif ref_token:
                    errors.append({
                        "ref_word": reference_words[ref_start + k],
                        "pred_word": "<inget ord>",
                        "type": "missat ord",
                        "confidence": 0.0
                    })

                elif pred_token:
                    errors.append({
                        "ref_word": "<inget ord>",
                        "pred_word": predicted_words[pred_start + k],
                        "type": "extra ord",
                        "confidence": 0.0
                    })
    
    return errors

def generate_feedback(
        reference_text, 
        predicted_text, 
        error_list
    ):
    if not predicted_text:
        return "Bra försök! Det var lite svårt att höra, ska vi prova att läsa meningen tillsammans?"
    
    if not error_list:
        return "Snyggt! Du läste allting rätt!"

    def error_priority(e):
        type_weights = {
            "missat ord": 0, 
            "annat ord": 1, 
            "extra ord": 2,
            "felaktigt uttal": 3
        }
        return (type_weights.get(e['type'], 3), e.get('confidence', 0.0))

    errors_sorted = sorted(error_list, key=error_priority)
    top_errors = errors_sorted[:1]

    error_contexts = []
    for error in top_errors:
        if error['type'] == "missat ord":
            error_contexts.append(f"Barnet hoppade över ordet '{error['ref_word']}'.")
        elif error['type'] == "annat ord":
            error_contexts.append(f"Barnet sa '{error['pred_word']}' istället för '{error['ref_word']}'.")
        elif error['type'] == "extra ord":
            error_contexts.append(f"Barnet lade till ordet '{error['pred_word']}' som inte fanns med.")
        elif error['type'] == "felaktigt uttal":
            error_contexts.append(f"Ordet '{error['ref_word']}' var lite svårt att uttala.")

    error_context_str = " ".join(error_contexts)

    SYSTEM_MESSAGE = (
        "Du är en vänlig och pedagogisk läslärare för barn.\n"
        "Regler:\n"
        "1. Svara i ETT enda stycke (inga radbrytningar).\n"
        "2. Ha förståelse att barnet tycker det är jobbigt att göra fel.\n"
        "3. Jämför med enkla ord för att förklara.\n"
        "4. Håll tonen varm och personlig.\n"
        "5. Tala alltid direkt till barnet.\n"
        "6. Ge tips på uttal genom stavelser för de orden som blivit fel.\n"
    )

    FEEDBACK_PROMPT = (
        "Här är exempel på hur du ska svara:\n\n"

        "Exempel 1 (Annat ord):\n"
        "Mening: Hunden springer fort.\n"
        "Misstag: Barnet skulle läsa 'springer' men sa 'hoppar'.\n"
        "Svar: Ska vi pröva att läsa en gång till? Tänk lite extra på ordet sp-ring-er\n\n"

        "Exempel 2 (Missat ord):\n"
        "Mening: Det var en mörk natt.\n"
        "Misstag: Barnet hoppade över ordet 'mörk'.\n"
        "Svar: Ibland kan det vara svårt att höra vissa ord. Vi prövar en gång till\n\n"

        "Exempel 3 (Felaktigt uttal):\n"
        "Mening: Theo drog av sig strumpan.\n"
        "Misstag: Barnet skulle läsa 'Theo' (namn) men sa 'Tio'.\n"
        "Svar: Vissa ord låter väldigt likt! Försök vara lite extra tydlig på The-o\n\n"

        "Exempel 4 (Extra ord):\n"
        "Mening: Katten sitter på mattan.\n"
        "Misstag: Barnet lade till ordet 'en' som inte fanns med.\n"
        "Svar: Katten sitter på en matta men också just den här mattan. Vi försöker läsa meningen en gång till\n\n"

        "Nu är det din tur.\n"
        "Mening: {reference_text}\n"
        "Misstag: {error_context}\n\n"
        
        "Ge din feedback (max två meningar):"
    )

    formatted_prompt = FEEDBACK_PROMPT.format(
        reference_text=reference_text,
        error_context=error_context_str
    )

    response = client.responses.create(
        model="gpt-5-nano",
        input=[
            {"role": "developer", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": formatted_prompt}
        ]
    ).output_text

    sentences = re.split(r'(?<=[.!?])\s+', response.replace("\n", " ").strip())
    final_response = " ".join(sentences[:2])

    return final_response


if __name__ == "__main__":
    model = whisperx.load_model(
        MODEL_ID,
        device=DEVICE,
        compute_type="float16"
    )
    align_model, metadata = whisperx.load_align_model(
        model_name=ALIGN_MODEL_ID,
        device=DEVICE,
        language_code="sv"
    )
    client = OpenAI()
    
    df = load_pfstar(DATA_PATH)
    
    assessments = [
        assess_reading(audio_path, reference_text)
        for audio_path, reference_text in tqdm(zip(df["wav_path"], df["prompt"]), total=len(df))
    ]
    
    results = pd.DataFrame(assessments)
    results.to_csv(OUTPUT_FILE, index=False)