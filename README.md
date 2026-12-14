# Turkish-Quantum-PEFT (Bilge-Q)

**Soru:** Bilge-9B-Base'e eklenen parametrik kuantum devre (PQC) adaptörleri, Türkçenin eklemeli morfolojisini aynı parametre bütçesindeki klasik adaptörlerden daha iyi öğrenebilir mi?

Umut Kuzu · Kocaeli Üniversitesi · Bridge to Bridge Studio

## Çalışma düzeni
- **Kod ve sonuçlar:** bu klasör (Umut_SSD), Git ile sürümlenir.
- **GPU:** VS Code'daki Google Colab eklentisi. Notebook burada açılır, kernel olarak Colab sunucusu (T4) seçilir.
- Colab sunucusu SSD'yi görmez: sonuçlar notebook çıktılarına ve `results/` altına yazılır.

## Klasörler
| Yol | İçerik |
|---|---|
| `src/tqpeft/pqc.py` | PyTorch içinde toplu (batched) çalışan PQC simülatörü |
| `src/tqpeft/adapters.py` | Ortak gövdeli adaptörler: `linear` (LoRA), `mlp`, `pqc`, `pqc_noent` |
| `tests/` | PQC'nin bağımsız matris referansına karşı doğruluk testleri |
| `notebooks/` | Colab'de çalışan deney notebook'ları |
| `notes/` | Araştırma protokolü ve günlük |
| `results/`, `data/` | Deney çıktıları ve veri setleri (büyük dosyalar Git dışı) |

## Testler (yerelde, GPU gerekmez)
```bash
pip install torch numpy pytest
python -m pytest tests -q
```

## Kural
Kuantum üstünlüğü varsayılmaz. Her kuantum sonucu, aynı parametre bütçesindeki klasik kontrolle birlikte raporlanır.
