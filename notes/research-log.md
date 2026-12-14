# Araştırma günlüğü

## 2026-12-14
- Proje iskeleti kuruldu.
- `pqc.py`: PQC simülatörü bağımsız Kronecker-çarpım referansıyla doğrulandı (n = 2–6, dolanıklıklı/dolanıksız). 8 qubit, 4 katman = 96 parametre. CPU'da 4096 token için ileri + geri ≈ 0,9 s.
- `adapters.py`: dört çekirdek aynı A/B gövdesini paylaşıyor; eşleşmiş MLP 93 parametre (PQC 96).
- Sıradaki: `01_bilge_inspect.ipynb` Colab T4'te çalıştırılacak.

## 2026-12-14 — Notebook 01 sonuçları (Colab T4, rev 80a1afc)
- Mimari: Qwen3ForCausalLM, 36 katman, hidden 4096, GQA 32/8, vocab 144k, bağlı olmayan gömmeler; hesaplanan ≈9,03 milyar parametre (bnb'nin 5,11 milyar raporu 4-bit paketlemeden).
- 4-bit NF4: footprint 5,85 GB, tepe 6,07 GB. Üretim 3,3–9,5 tok/s (bf16 T4'te öykünme olabilir → fp16 ile tekrar).
- Tokenizer: fertility 1,38; morfem sınırı P=0,85 R=0,32 F1=0,47 (16 kelime). Ek zincirleri tek token'da toplanıyor → morfolojik bilgi harici çözümleyiciden gelmeli.
- Minimal çift ön testi: 9/9 (tavan etkisi; TurBLiMP gerekli).
- Rapor: reports/bilge_report_01.pdf
