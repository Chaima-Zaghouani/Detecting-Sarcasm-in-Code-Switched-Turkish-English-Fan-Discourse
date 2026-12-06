"""SarcasmLens presentation helpers."""

from sarcasm_features import cues

LABELS = [
    "non-sarcastic",
    "ambiguous",
    "sarcastic"
]

COLORS = [
    "#34d399",
    "#fbbf24",
    "#fb7185"
]

EXAMPLES = {'Non-sarcastic': ('Yeni bölüm nasıldı?', 'Bence it was really good.', 'non-sarcastic'),
 'Ambiguous': ('The coach changed the formation again.',
               'Şaka gibi! Interesting decision. Maybe it is what we needed.',
               'ambiguous'),
 'Sarcastic': ('Yes, but apparently people feel bad for *you*, which you seem to be enjoying. '
               'Drunk driving is fucking stupid, it is an asshole move. There is *no* excuse for '
               "it, ever. It's beyond me why people show sympathy to someone driving drunk. It's a "
               'little like messing around with a gun while drunk...',
               'Wow. Cidden, Must be **amazing** to be the only person to never have done anything '
               "wrong.. anything you regretted.. anything that caused someone else harm. I don't "
               'see him enjoying people feeling sorry for him, I see him answering questions '
               'people ask him on an AmA with what seems to be honesty and openness. Granted, it '
               'was stupid to drive drunk, even more absurd to have a passenger on the back of a '
               'motorcycle when drunk. But it happened. I am pretty sure unless you have been in a '
               'similar situation you have no comprehension of what this guy is going through / '
               "has gone through. I actually do know what it's like for someone on the family's "
               'side of this. Eerily similar, except the passenger was male. It was an accident '
               'resulting of a huge lapse in judgement. We lost someone, but so did the guy '
               'driving. We were angry at first, then just sad. He got a much harsher sentence (at '
               'least in my opinion. Less fine, more time) even though we spoke for him during the '
               'legal proceedings. I still talk to him regularly (he calls / e-mails as often as '
               'he can) and after several years I went from not knowing what to do when he '
               "actually called to enjoying our conversations again. Again, I don't really know. "
               'You may have been in a similar situation and have nothing but rage for the person '
               'involved, but your post just seemed like it came from a place of complete '
               'ignorance and rubbed me the wrong way. /endrant',
               'sarcastic'),
 'Challenging example': ('Takım yine kaybetti.',
                         'Harika, another perfect performance!',
                         'sarcastic')}


EXAMPLE_SOURCES = {
    "Non-sarcastic": "Selected illustrative example",
    "Ambiguous": "Selected illustrative example",
    "Sarcastic": "Selected historical test example (rd_0191)",
    "Challenging example": "Selected illustrative failure case"
}


def linguistic_indicators(parent, reply):

    c = cues(reply, parent)

    return {
        "Sentiment contrast": bool(c[7] or c[8]),
        "Mixed sentiment in reply": bool(c[9]),
        "Intensifier tokens": bool(c[11]),
        "Irony phrases": bool(c[12]),
        "Explicit /s marker": bool(c[13]),
        "Repeated punctuation": bool(c[17]),
        "Selected expressive emojis": bool(c[20]),
        "Bilingual dictionary cues": bool(c[24])
    }
