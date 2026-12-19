# ScamSentry turn-by-turn dataset

Phone-call transcripts cut off after caller turns, so a model learns to judge a call **while it is happening**.
Each row holds the conversation so far and a JSON answer with a verdict, scam tactics and advice.

## Why it exists

On the public synthetic calls used here, a word-count model (TF-IDF with logistic regression) ranks scam calls
above genuine ones almost perfectly (AUC 1.0). It learns the *topic*: "Social Security" means scam, "delivery"
means genuine. On calls where both sides share a topic, its final AUC falls to 0.67.

**Scam twins** address this. A scam call and a genuine call share the topic and a similar opening, and differ in
what the caller does: asking for a code, payment, screen access or secrecy, or letting the person check independently.

## Sources

| Part | Origin | Licence | Used for |
|---|---|---|---|
| Public calls | [scam-dialogue](https://huggingface.co/datasets/BothBosu/scam-dialogue), [multi-agent-scam-conversation](https://huggingface.co/datasets/BothBosu/multi-agent-scam-conversation) | Apache-2.0 | Training, validation, test |
| Unseen source | [single-agent-scam-conversations](https://huggingface.co/datasets/BothBosu/single-agent-scam-conversations) | Apache-2.0 | Test only |
| Real calls | [youtube-scam-conversations](https://huggingface.co/datasets/436-4/youtube-scam-conversations) | Apache-2.0, as stated by its uploader | Test only |
| Template twins | `src/make_train_twins.py` | Apache-2.0 | Training, validation |
| Hand-written twins | `data/twins_test.txt`, `data/twins_test_extra.txt` | Apache-2.0 | Test only |

The template twins and the test twins were written with the help of an AI assistant (Claude). The public calls are
synthetic too. Only the 20 YouTube calls come from real conversations, and all 20 are scams.

## Splits

| File | Calls | Scam calls | Rows |
|---|---|---|---|
| `test_twins` | 22 | 11 | 88 |
| `test_twins_extra` | 24 | 12 | 96 |
| `test_real_youtube` | 20 | 20 | 288 |
| `test_unseen_source` | 462 | 62 | 3,033 |
| `test_seen_sources` | 348 | 152 | 2,031 |
| `val` | 323 | 168 | 2,074 |

`val_twins` adds 770 validation rows on four topics that are not used in training.

## Leakage controls

- Speaker names are normalised. The originals use "Suspect" and "Innocent", which hint at the answer.
- Near-duplicate public calls (TF-IDF cosine above 0.6) are kept in the same split.
- 1,138 calls from the unseen source were dropped because they were linked to near-duplicates in the other sources.
- 649 training rows were removed because their prompt also occurred in validation or test data.
- Template twins and test twins use different topics and share no caller sentence of five or more words.

## Row format

```json
{"prompt": "You are monitoring a live phone call. ... Conversation so far:\nCaller: ...",
 "completion": "{\"verdict\": \"SCAM\", \"tactics\": [\"asks_payment\"], \"advice\": \"...\"}"}
```

## Limitations

- **Tactic labels are weak labels.** They come from keyword rules in `src/build_dataset.py`, not human annotation.
- **Early turns carry the label of the whole call.** Twins can open identically, so some early rows are ambiguous
  by design. The right behaviour there is a middling risk score.
- **The twin tests are small.** They hold 22 and 24 calls, so one call changes a rate by 8 to 9 points.
- **The second twin set was added later.** It was written after seeing the untouched base model's score on the first
  set, but before any training. It includes genuine callers who ask for a delivery code or mention a payment.
- **English only.** Some scenarios are set in India, but there is no Hindi or Hinglish text.
- **No genuine real-world calls.** False alarm rates are measured on synthetic and written calls only.
