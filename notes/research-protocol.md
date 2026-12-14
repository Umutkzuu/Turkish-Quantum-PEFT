# Araştırma protokolü — v0.1 (14 Aralık 2026)

## Araştırma sorusu
Morfoloji duyarlı PQC adaptörler, Bilge-9B-Base üzerinde, eşit parametre bütçesindeki klasik doğrusal olmayan adaptörlere kıyasla Türkçe dilbilgisi ve dil modelleme performansında fark yaratır mı?

## Ayak 1 — Bilge-9B'nin Türkçe morfoloji karakterizasyonu (kuantumdan bağımsız)
- Tokenizer: fertility, morfem sınırı uyumu (precision / recall / F1)
- TurBLiMP: 16 olgu, minimal çift doğruluğu (sıfır atış)
- TurkishMMLU: baseline
- 4-bit NF4 ile BF16 arasındaki fark (erişilebilir GPU'da)

## Ayak 2 — Adaptör karşılaştırması
Ortak gövde: `y = Wx + s · B f(Ax)`, A ve B tüm modellerde aynı boyutta. Yalnızca `f` değişir.

| Model | f | Rol |
|---|---|---|
| A | — | Dondurulmuş Bilge |
| B | identity | LoRA, rank r |
| C | tanh-MLP (eşit parametre) | Klasik doğrusal olmayan kontrol |
| D | PQC, CNOT halkası | Kuantum adaptör |
| E | PQC, dolanıklık yok | Ablation |
| F | D + morfolojik girdi | Morfoloji duyarlı kuantum adaptör |
| G | QPA (kuantum devre ağırlık üretir) | Gerçek QPU'ya taşınabilir kol |

Kurallar: ≥3 seed, aynı veri ve adım sayısı, parametreler `projeksiyon + çekirdek` olarak ayrı raporlanır.

## Açık kararlar
- Eğitim verisi / görevi (TurBLiMP eğitim için kullanılmaz)
- Hedef katmanlar (`q_proj`, `v_proj`?) — notebook 01 sonucuna göre
- r = qubit sayısı: 4 / 8 / 12
