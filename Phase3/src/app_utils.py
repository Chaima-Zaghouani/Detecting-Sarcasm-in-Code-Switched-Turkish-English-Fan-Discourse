"""Public-safe presentation helpers; no dataset access."""
from sarcasm_features import cues
LABELS=['non-sarcastic','ambiguous','sarcastic']
COLORS=['#34d399','#fbbf24','#fb7185']
EXAMPLES={
 'Literal praise': ('Yeni bölüm nasıldı?', 'Bence it was really good.', 'non-sarcastic'),
 'Ambiguous reaction': ('Yeni transfer hakkında ne düşünüyorsun?', 'Interesting choice, bakalım.', 'ambiguous'),
 'Mock praise': ('Takım yine kaybetti.', 'Harika, another perfect performance!', 'sarcastic'),
 'Explicit irony marker': ('Takım son sırada.', 'Tabii ki we are the best team ever /s', 'sarcastic'),
}
def linguistic_indicators(parent,reply):
    c=cues(reply,parent)
    return {'Sentiment contrast': bool(c[7] or c[8]), 'Mixed sentiment in reply':bool(c[9]), 'Intensifier tokens':bool(c[11]), 'Irony phrases':bool(c[12]), 'Explicit /s marker':bool(c[13]), 'Repeated punctuation':bool(c[17]), 'Selected expressive emojis':bool(c[20]), 'Bilingual dictionary cues':bool(c[24])}
