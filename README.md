# transformer_arch

Bir Transformer dil modelini **kütüphane çağrılarına başvurmadan, sıfırdan kodlayarak**
öğrenmek için hazırlanmış Türkçe ders notları. Buradaki amaç sadece "model nasıl çalıştırılır"
değil; **model eğitiminin ince teknik ayrıntılarını** — shape'ler, gradient akışı, maskeler,
ölçekleme, optimizer davranışı — "neden böyle?" sorusunu cevaplamadan bırakmadan anlamak
ve bunu Türkçe olarak yayınlamak.

> `model = GPT2LMHeadModel.from_pretrained(...)` demek başka bir iş,
> `attention` satırının neden `sqrt(d_k)`'ya bölündüğünü bilmek başka bir iş.
> Bu repo ikinci iş için var.

Nereden başlayacağını bilmiyorsan doğrudan **[Nasıl okunur?](#nasıl-okunur-sıralı-öğrenme-yolu)**
bölümüne git; dosyaların işlenmesi gereken bir sırası var.

Tüm örnekler tek bir veri seti üzerinde yürüyor: Project Gutenberg'in
*The Adventures of Sherlock Holmes* metni (`sherlock.txt`). Karakter düzeyinde
tokenizer kullanıldığı için model çok küçük; bu, tekniği anlatırken sadeleşmemizi
sağlıyor.

---

## Hızlı başlangıç

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

pip install -r requirements.txt

# Sherlock metnini indir (depoya dahil değil) - Project Gutenberg eBook #1661:
#   https://www.gutenberg.org/ebooks/1661
#   https://www.gutenberg.org/cache/epub/1661/pg1661.txt  -> sherlock.txt olarak kaydet
# ~562 bin karakter, karakter düzeyinde vocabulary bu sürümde 88.

python ders.py                          # sherlock.txt yoksa küçük örnek metinle çalışır
python ders.py --text sherlock.txt
python ders.py --text sherlock.txt --steps 1000
```

`ders.py`, o ana kadar işlenen tüm dersleri sırayla çalıştırıp her dersin çıktısını
ekrana basan tek dosyalık bir referans. Not defterleri ise aynı konuların
hücre hücre anlatımı.

---

## Nasıl okunur? (sıralı öğrenme yolu)

Bu repo **başucu referansı değil, işlenmesi gereken bir sıradır.** Sıra tesadüfi değil:
önce *eğitimin kendisi* (kayıp, gradient, optimizer), sonra *temsil* (embedding, bağlam),
en son *attention*. Attention'a ilk sıradan başlayan biri formülü ezberler ama
neden işediğini söyleyemez.

| # | Oku / çalıştır | Konu | Bunu cevaplayabiliyorsan geç |
|---|---|---|---|
| 1 | `sherlockGPT_train_explain.ipynb` (01→05) | Tokenizer → `x`/`y` kaydırması → logits → softmax → cross-entropy → gradient → optimizer | `loss.backward()` ile `optimizer.step()` arasındaki fark ne? Neden `zero_grad()` gerekir? |
| 2 | `sherlockGPT_biagram_language_model.ipynb` | İlk gerçek eğitim: veri temizliği, train/val split, `get_batch`, 10000 adım, `generate()` | `[B, T, C]` logits neden `[B*T, C]`'a reshape ediliyor? |
| 3 | `ders.py` → `lesson_1`…`lesson_6` | Aynı konuların tek dosyada, yorumlu referansı; `--steps` ile oynayarak deney | Bigram modelinin bağlamı kaç token'dan ibaret? |
| 4 | `sherlockGPT_biagram_to_transformer_01.ipynb` | Bigram'ın kısıtı (`the`/`she`), embedding shape'i, ortalama ile bağlam toplamanın çöküşü (`the`/`hte`), self-attention matematiği | Embedding neden tek başına bağlam taşımaz? Ortalama neden sıra bilgisini öldürür? |
| 5 | `scaled_dot-product_attention.ipynb` | `sdp_attention(q, k, v)`, weight matrisinin satır satır okunması, `sqrt(d_k)` ölçeklemesi | Weight matrisinde satır kim, sütun kim? `sqrt(d_k)` olmadan ne olur? |
| 6 | `ders.py` → `lesson_8`, `lesson_9` | Causal maske; Q/K/V'nin `nn.Linear` ile öğrenilebilir olması; eğitimde gradyanın akışı | Maske neden `0` ile değil `-inf` ile yapılıyor? |
| 7 | `multi_head_attention.ipynb` | Head'ler, `d_k = d_model // num_heads`, `view`+`transpose` ile bölme, concat ve `W_o` çıkış projeksiyonu | `[B, T, D]` tensör head'lere nasıl bölünüyor? `W_o` ne işe yarıyor? |
| 8 | `positional_encoding.ipynb` | Sin/cos encoding, boyut bazlı frekanslar, sıra bilgisinin geri gelişi | Attention sıra bilgisini neden kendi başına üretemez? |

Bu sekiz adımın sonunda elinde sıfırdan kodlanmış bir attention katmanı, onu
eğiten bir döngü ve sıra bilgisi eksikliği hakkında **kodla gösterilmiş** bir argüman olur.
Sonrası `Yol haritası` bölümünde (transformer bloğu, örnekleme, BPE, checkpoint).

### Okuma kuralları

1. **Sırayı bozma.** 6. adımı 2. adımı atlayınca okursan, Q/K/V sana keyfi üç matris gibi görünür.
2. **Önce tahmin et, sonra çalıştır.** Her hücreyi çalıştırmadan önce çıktısını sesli söyle;
   tutmayan yer not almaya değer — repodaki "İnce teknik ayrıntılar" listesi çoğunlukla oradan çıktı.
3. **Shape yazdırmayı bırakma.** Her yeni tensor için `.shape`. Transformer kodundaki hataların
   büyük kısmı matematik değil shape hatasıdır.
4. **Sayıları değiştirerek boz.** `lr`, `n_embed`, `block_size`, `head_size`'ı değiştir;
   maskeyi sil; `sqrt(d_k)` bölmesini kaldır. Bozmadan neyin ne işe yaradığı anlaşılmıyor.
5. **Kopyalama, yeniden yaz.** Her dosyayı kapattıktan sonra o mekanizmayı boş bir `.py`
   dosyasında hatırlayarak yaz. Yazamıyorsan okuduysan sayılmaz.
6. **Ortam seçimi.** Notebook'lar Colab'da çalışır (Drive'a bağımlı hücreleri silmen gerekebilir);
   yerelde tek dosyalık `ders.py` daha pratik.

---

## Dosyalar ve durumları

| Dosya | Konu | Durum |
|---|---|---|
| `ders.py` | Ders 1–9'un tek dosyada, yerelde çalıştırılabilir hâli | ✅ çalışıyor |
| `sherlockGPT_train_explain.ipynb` | Ders 1–5: tokenizer → input/target → softmax → loss → optimizer | ✅ tamam |
| `sherlockGPT_biagram_language_model.ipynb` | Bigram dil modeli: veri hazırlama, eğitim, metin üretimi | ✅ tamam |
| `sherlockGPT_biagram_to_transformer_01.ipynb` | Bigram kısıtı → embedding → context aggregation → self-attention matematiği | 🚧 devam ediyor |
| `scaled_dot-product_attention.ipynb` | `sdp_attention(q, k, v)` fonksiyonu ve weight tensörünün okunması | ✅ tamam |
| `multi_head_attention.ipynb` | `MultiHeadAttention` sınıfı, head başına farklı ilişkiler | ✅ şimdilik bağımsız örnek |
| `positional_encoding.ipynb` | Sin/cos positional encoding ve boyut bazlı frekans davranışı | ✅ şimdilik bağımsız örnek |
| `sherlock.txt` | Project Gutenberg metni | opsiyonel (depoya dahil değil) |

Not: Notebook'lar Google Colab'da yazıldı ve ilki `%cd /content/drive/MyDrive/transformers`
satırıyla Drive'a bağımlı; yerelde doğrudan çalışmaz. Yerel denemeler için `ders.py` kullanın.

---

## Derslerin akışı

| # | Ders | Kodda görülen kritik davranış |
|---|---|---|
| 1 | **Tokenizer** | `stoi` / `itos` sözlükleri, `encode` / `decode`. Sözlükte olmayan karakter `KeyError` verir → OOV problemi daha ilk derste ortaya çıkar. |
| 2 | **Input, target, context** | `x = data[:4]`, `y = data[1:5]`. Hedef, girdinin **bir kaydırılmışıdır**; tahmin görevi budur. |
| 3 | **Logits, softmax, loss** | Softmax logits'u olasılığa çevirir, satır toplamı 1 olur. Cross-entropy için shape `[B, C]` olmalı. |
| 4 | **Cross-entropy ve gradient** | `loss.backward()` sadece gradient **biriktirir**, ağırlığı değiştirmez. Logit gradyanı `softmax − one_hot`'tur. |
| 5 | **Ağırlıklar ve optimizer** | `optimizer.zero_grad()` unutulursa gradientler toplanır. `lr=0.001 / 0.1 / 1.0` karşılaştırması aynı başlangıçla ölçülür. |
| 6 | **Bigram modeli** | `nn.Embedding(vocab, vocab)`: her karakter doğrudan bir sonraki karakterin logit vektörüdür. Eğitim + `generate()`. |
| 7 | **Embedding ve bağlam** | `nn.Embedding(vocab, 4)` çıktısı `[B, T, 4]`. `the` ve `she`'nin **son karakter embedding'i aynıdır** → embedding tek başına bağlam taşımaz. |
| 8 | **Causal scaled dot-product attention** | Q/K/V sabit. `tril` maskesi + `-inf` → geleceğe bakan ağırlıklar tam olarak `0.0`, satır toplamları `1.0`. |
| 9 | **Öğrenilebilir Q/K/V** | `nn.Linear` ile Q/K/V; `register_buffer('tril')` eğitimle güncellenmez ama modelle taşınır. Eğitimde Q ağırlığının gradyanı akar, loss düşer. |

---

## İnce teknik ayrıntılar (kodda doğrulananlar)

Bunlar genel bilgi değil, bu repodaki kodun **gerçekten ürettiği** gözlemler:

**Eğitim döngüsü**
- `loss.backward()` ağırlıkları değiştirmez; değişikliği `optimizer.step()` yapar. Arada `zero_grad()` yoksa eski gradyan yeniye eklenir.
- Cross-entropy, `log_softmax` + negatif log olasılığın (NLL) birleşimidir; bu yüzden logits'u **normalize etmeden** vermek gerekir.
- 3 boyutlu `[B, T, C]` logits, `F.cross_entropy`'ye `[B*T, C]` olarak reshape edilerek verilir; hedef de `[B*T]`. Bunu atlamak en sık yapılan hatadır.
- Tek bir train batch'in loss'u gürültülüdür; doğrulama loss'u birden fazla batch'in ortalamasıyla ölçülür.

**Temsil ve bağlam**
- Bigram'da embedding `(vocab, vocab)`, Transformer'da `(vocab, n_embed)`. İlki doğrudan logit üretir, ikincisi sadece **başlangıç vektörüdür**.
- `the` ve `she` → son karakter embedding'i aynı (`torch.allclose` → `True`). Sadece embedding'e bakarak bağlam ayrımlanamaz.
- Ortalama alarak bağlam toplamak sıra bilgisini yok eder: `the` ile `hte` aynı ortalamayı verir.

**Attention**
- `scores = Q @ K.T / sqrt(d_k)`: ölçekleme olmadan `d_k` büyüdükçe nokta çarpımının varyansı büyür, softmax doygunlaşıp bir one-hot'a (gradient'in ~0 olduğu bölgeye) kaçar.
- Causal mask `-inf` ile yapılır, sıfır ile değil; böylece softmax sonrası kapanan ağırlıklar tam `0.0` olur ve satır toplamı yine 1 kalır.
- Q/K/V'yi üreten `nn.Linear` katmanlarında `bias=False` tercih edilir; mutlak kaydırma attention ağırlığını değil sonraki katmanı ilgilendirir.
- Mask `register_buffer` ile tutulur: eğitilebilir parametre değildir ama `model.to(device)` ile birlikte cihaza taşınır.
- **Self-attention sıraya körüdür:** `the` ve `she` attention çıktısında ayrışırken `the` ve `hte` **aynı çıkmaya devam eder**. Sıra bilgisi ancak positional encoding ile gelir.
- `multi_head_attention.ipynb`'deki `MultiHeadAttention` sınıfında **causal mask yok** — yani şu hâliyle encoder (iki yönlü) tarzı çalışır. Bir dil modeli için `scores`'a üçgen maske eklenmeli; bu, bilinçli olarak bırakılmış bir alıştırmadır.
- `transpose(1, 2)` sonrası `view()` kullanmak istersen `contiguous()` şart: transpose tensörün bellek düzenini değiştirir, `view` ise ardışık bellek ister. Bu yüzden kodda `out.transpose(1, 2).contiguous().view(B, T, D)` yazıyor.

**Ölçekler**
- Attention ağırlıkları `[B, T, T]`: satır = soran token (query), sütun = bakılan token (key).
- `block_size` = bağlam penceresi; attention maliyeti `T²` ile büyüdüğü için küçük tutulur.

---

## Örnek çıktı (Ders 9, `python ders.py --text sherlock.txt --steps 200`)

```text
Öğrenilebilir parametreler: ['key.weight', 'query.weight', 'value.weight']
Maske buffer (öğrenilemez): (8, 8)
Her satırın toplamı 1 mi? True
Gelecek maskelendi mi? True
Q ağırlığının gradienti var mı? True
Step    0 | train batch loss: 4.5080
Step  199 | train batch loss: 3.0560

Sadece embedding: the/she son karakter aynı mı? True
Attention sonrası the/she farklandı mı? True
Ama the/hte hâlâ aynı mı (sıra bilgisi yok)? True
```

Son üç satır bütün hikâyeyi özetler: **embedding bağlam bilmez, attention bağlamı toplar,
ama sıra bilgisini yine de bilemez.**

---

## Yol haritası

- [x] Ders 9: Q/K/V'yi `nn.Linear` ile öğrenilebilir yapmak
- [ ] Ders 10: Multi-head attention — head sayısı, concat + çıkış projeksiyonu, `head_size = n_embed // num_heads`
- [ ] Ders 11: Positional encoding ekleyip `the` / `hte` ayrımını gerçekten yaptırmak
- [ ] Ders 12: Feed-forward, residual bağlantı, LayerNorm → tek Transformer bloğu
- [ ] Ders 13: Blokları yığmak, train/val loss eğrisi, overfitting'i gözlemlemek
- [ ] Ders 14: Örnekleme: temperature, top-k; `multinomial`'ın üretimdeki rolü
- [ ] Ders 15: AdamW, öğrenme oranı takvimi, warmup ve gradient clipping
- [ ] Ders 16: Karakter tokenizer → BPE; `vocab_size`'ın maliyete etkisi
- [ ] Ders 17: Parametre sayısı, activation belleği ve `block_size` hesabı
- [ ] Ders 18: Checkpoint kaydetme / yükleme, yeniden üretilebilirlik (`manual_seed`)

---

## Ortam

- Doğrulanan: Python + `torch 2.15.0+cpu`, CUDA yok — her şey CPU'da çalışıyor.
- `requirements.txt`: `torch`, `nbformat`.
- Notebook'lar Colab badge'i içerir; GitHub üzerinden Colab'da açılabilir.
- `sherlock.txt` okunurken `utf-8-sig` kullanılır ve Gutenberg başlık/son
  imleçleri (`*** START OF THE PROJECT GUTENBERG EBOOK ***`) temizlenir —
  temizlenmezse model hiçbir metne ait olmayan biçim karakterlerini öğrenmeye çalışır.

## Kaynaklar

Konu sırası ve yaklaşım, Transformer'ı sıfırdan kodlayan açık kaynaklı eğitim
materyallerinden (nanoGPT tarzı "let's build GPT" anlatımları) ilham almıştır;
kod ve açıklamalar bu repo için yazılmıştır.
Temel okuma: *Attention Is All You Need* (Vaswani ve diğerleri, 2017).



