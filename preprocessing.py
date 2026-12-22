import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

slang = {
 # negasi
 'gak':'tidak','ga':'tidak','nggak':'tidak','ngga':'tidak','nga':'tidak','tdk':'tidak','gk':'tidak',
 'g':'tidak','tak':'tidak','gaada':'tidak ada','gajelas':'tidak jelas','enggak':'tidak','engga':'tidak',
 # umum
 'udh':'sudah','udah':'sudah','sdh':'sudah','blm':'belum','belom':'belum','blom':'belum',
 'brg':'barang','brng':'barang','brgnya':'barang','bgt':'banget','bngt':'banget','bagu':'bagus','bgus':'bagus',
 'yg':'yang','dgn':'dengan','dg':'dengan','krn':'karena','karna':'karena','utk':'untuk','untk':'untuk',
 'jg':'juga','jgn':'jangan','sy':'saya','sya':'saya','aq':'saya','aku':'saya','klo':'kalau','kalo':'kalau',
 'tp':'tapi','hrs':'harus','lbh':'lebih','sm':'sama','sama2':'sama','trs':'terus','dtg':'datang',
 'nyampe':'sampai','sampe':'sampai','lmbat':'lambat','lelet':'lambat','cmn':'cuma','cuman':'cuma',
 'org':'orang','bs':'bisa','bsa':'bisa','sllu':'selalu','sblm':'sebelum','dolo':'dulu','dlu':'dulu',
 'pake':'pakai','dipake':'dipakai','dapet':'dapat','telor':'telur','expedisi':'ekspedisi','ekspedisinya':'ekspedisi',
 'pengirimannya':'pengiriman','kirimnya':'kirim','kecewaa':'kecewa','komplain':'komplain','complain':'komplain',
 'sesuai2':'sesuai','tdak':'tidak','tdkk':'tidak','trims':'terima kasih','makasih':'terima kasih',
}

NEGATORS = {'tidak', 'bukan', 'belum', 'kurang', 'jangan'}
NEG_OK_STOP = {'ada', 'bisa', 'dapat'}          # stopword yang tetap bermakna setelah negasi (tidak_ada, tidak_bisa)
SKIP_AFTER_NEG = {'yang', 'nya', 'ya', 'sih', 'deh', 'dong', 'kok', 'nih', 'juga', 'sangat', 'banget', 'terlalu', 'begitu'}

stopwords = set(StopWordRemoverFactory().get_stop_words()) - NEGATORS
GENERIC_STOP = {
 # e-commerce generik
 'barang','produk','seller','toko','penjual','tokopedia','order','pesan','beli','terima','kasih','admin','kak','gan','sis','min','bos',
 # filler
 'nya','sih','deh','dong','lah','kok','nih','aja','saja','ya','yah','juga','jadi','buat','udah','sudah','mau','bisa','lagi','kali','pas',
 'kalau','padahal','sama','ada','dapat','cuma','lalu','terus','langsung','banget','sekali','sangat','mohon','maaf','tapi','karena',
 # ungkapan emosi (tidak membedakan jenis kendala)
 'kecewa','sayang','parah','semoga','harap',
}
stopwords |= GENERIC_STOP

stemmer = StemmerFactory().create_stemmer()
stem_cache = {}
def stem_word(w):
    if w not in stem_cache:
        stem_cache[w] = stemmer.stem(w)
    return stem_cache[w]

def preprocess(text):
    t = str(text).lower()
    t = re.sub(r'https?://\S+|www\.\S+', ' ', t)      # URL
    t = re.sub(r'[^a-z\s]', ' ', t)                    # angka, emoji, tanda baca
    t = re.sub(r'(.)\1{2,}', r'\1', t)                 # huruf berulang: "lamaaa" -> "lama"
    toks = ' '.join(slang.get(w, w) for w in t.split()).split()   # normalisasi slang (bisa jadi >1 kata)

    out, i = [], 0
    while i < len(toks):
        w = toks[i]
        if w in NEGATORS:
            j = i + 1
            while j < len(toks) and j <= i + 3 and (toks[j] in SKIP_AFTER_NEG or len(toks[j]) <= 2):
                j += 1
            if j < len(toks) and toks[j] not in NEGATORS and len(toks[j]) > 2 \
               and (toks[j] not in stopwords or toks[j] in NEG_OK_STOP):
                out.append(f'{w}_{stem_word(toks[j])}')
                i = j + 1
                continue
            i += 1                                      # negasi berdiri sendiri: dibuang
            continue
        if len(w) > 2 and w not in stopwords:
            s = stem_word(w)
            if len(s) > 2 and s not in stopwords:
                out.append(s)
        i += 1
    return out
