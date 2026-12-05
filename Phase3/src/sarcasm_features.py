"""Exact feature adapter extracted from the hybrid training implementation."""
import html, re, unicodedata
import numpy as np

def norm(s):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', html.unescape(str(s))).casefold()).strip()

# Fixed, illustrative bilingual lexicons; not learned from test labels.
POS = set('good great amazing wonderful excellent perfect brilliant love happy nice best fantastic güzel harika mükemmel şahane süper iyi muhteşem müthiş'.split())
NEG = set('bad awful terrible horrible worst hate poor useless disaster stupid disappointing kötü berbat rezalet felaket saçma çöp başarısız'.split())
INTENSE = set('always never literally absolutely totally completely extremely every forever impossible unbelievable her zaman asla kesinlikle tamamen inanılmaz aşırı'.split())
IRONY = ['yeah right', 'as if', 'sure thing', 'of course', 'what a surprise', 'tabii ki', 'aynen öyle', 'hadi canım', 'sanki', 'güya']
TR = set('ama çünkü yani değil için çok biraz şimdi yine zaten bence böyle gerçekten nasıl neden bugün takım maç oyuncu'.split())
EN = set('the a an is are was were this that it they we you i and but because with for not very really just have has'.split())

def words(s): return re.findall(r'[^\W\d_]+', norm(s), flags=re.UNICODE)
def counts(tokens, lex): return sum(t in lex for t in tokens)
def cues(reply, parent):
    r, p = words(reply), words(parent)
    nr, np_ = max(1,len(r)), max(1,len(p))
    rp,rn,pp,pn = counts(r,POS),counts(r,NEG),counts(p,POS),counts(p,NEG)
    low = norm(reply)
    tr,en = counts(r,TR),counts(r,EN)
    return [np.log1p(len(reply)),np.log1p(len(r)),np.log1p(len(p)),rp/nr,rn/nr,pp/np_,pn/np_,
            float(rp>0 and pn>0),float(rn>0 and pp>0),float(rp>0 and rn>0),
            (rp-rn)/nr-(pp-pn)/np_,counts(r,INTENSE)/nr,
            sum(bool(re.search(r'(?<!\w)'+re.escape(x)+r'(?!\w)',low)) for x in IRONY),
            float(bool(re.search(r'(?<!\w)/s(?!\w)',low))),
            reply.count('!'),reply.count('?'),reply.count('...')+reply.count('…'),
            len(re.findall(r'[!?]{2,}',reply)),len(re.findall(r'(\w)\1{2,}',low)),
            sum(c.isupper() for c in reply)/max(1,sum(c.isalpha() for c in reply)),
            sum(c in '😂🤣🙄😏🤡😒' for c in reply),sum(c in '“”\"' for c in reply),
            tr/nr,en/nr,float(tr>0 and en>0),sum(c in 'çğıöşüÇĞİÖŞÜ' for c in reply)/max(1,len(reply))]

def features(df):
    pairs = df[['reply','parent_comment']].apply(lambda c:c.str.strip()).to_numpy(dtype=object)
    numeric = np.asarray([cues(r,p) for r,p in pairs],dtype=float)
    return np.column_stack([pairs,numeric])

