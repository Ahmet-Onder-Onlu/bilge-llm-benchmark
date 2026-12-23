# Bilge-9B Türkçe LLM Benchmark'ı

TÜBİTAK BİLGEM'in **Bilge** modellerinin, eş ölçekli Qwen ve Gemma modelleri ve bunların Türkçe türevleriyle doğruluk, hız ve maliyet karşılaştırması. Tüm modeller BF16 ile, **kuantizasyon yapılmadan**, aynı istemler ve aynı donanımla ölçüldü.

📄 **Makale (Türkçe, 20 sayfa): [paper/Bilge_makale.pdf](paper/Bilge_makale.pdf)**

> **English summary.** Independent benchmark of TÜBİTAK BİLGEM's Bilge models against similar-size Qwen and Gemma models and their Turkish fine-tunes: 13 Turkish tasks, serving speed and cost on one A100 80GB, BF16, no quantization. Bilge-9B-base produces Turkish text fastest (2,550 words/s, about 1.7x Qwen3-8B) because its tokenizer needs only 1.40 tokens per Turkish word. It has the lowest 13-task average (55.8%), trailing mainly in math and reasoning. The paper is in Turkish.

## Öne çıkanlar

- **Türkçe metni en hızlı ve en ucuz üreten model Bilge-9B.** 128 eşzamanlı istekte saniyede 2.550 Türkçe kelime üretiyor; bu, Qwen3-8B'nin 1,7 katı, Gemma-2-9B'nin 2,5 katı.
- **Bu fark tokenizer'dan geliyor.** Bilge bir Türkçe kelimeyi ortalama 1,40 token ile yazıyor; Qwen3 2,53, Gemma-2 2,15 token kullanıyor. Token/s olarak Qwen3-8B biraz daha hızlı.
- **13 görev ortalaması en düşük model de Bilge-9B (%55,8).** Fark en çok matematik ve akıl yürütmede açılıyor: GSM8K-TR'de 57,6, BBH-TR'de 34,6.
- **Türkçe sağduyu görevlerinde güçlü.** PIQA-TR'de 72,9 ile lider Turkish-Gemma'yla (73,1) başa baş; Qwen3-8B ve Gemma-2'yi anlamlı farkla geçiyor. Türkçe metni modelleme ölçüsü olan karakter başına bitte (BPC) de en iyi değer onun.
- **Doğrulukta lider Turkish-Gemma-9B (%65,8).**

## Doğruluk

![13 Türkçe görevde model başına doğruluk](assets/dogruluk.png)

| Model | 13 görev ort. | BİLGEM'in 4 seti | Bağımsız 8 set | GSM8K-TR | BBH-TR |
|---|---:|---:|---:|---:|---:|
| **Bilge-9B-base** | 55,8 | 63,0 | 50,7 | 57,6 | 34,6 |
| Qwen3-8B-Base | 60,9 | 63,4 | 56,5 | 77,0 | 46,5 |
| Gemma-2-9B | 57,8 | 63,4 | 55,1 | 60,5 | 44,7 |
| Turkish-Gemma-9B | **65,8** | **71,9** | **61,1** | 78,8 | **50,7** |
| Mergen-TR-Qwen3.5-9B | 60,9 | 69,9 | 54,1 | **82,7** | 43,3 |

Bilge ile dört rakip arasındaki 52 görev karşılaştırmasının 39'u istatistiksel olarak anlamlı (kesin McNemar testi, p < 0,05): 8'i Bilge lehine, 31'i aleyhine. Bilge, Qwen3-8B ve Gemma-2 ham (base) modeller; Turkish-Gemma ve Mergen ek eğitim görmüş türevler olduğu için bu ikisiyle karşılaştırma eşit koşullu değildir.

## Hız

![Token/s ve Türkçe kelime/s](assets/hiz.png)

| Model | Tek istek, kelime/s | En yüksek token/s | En yüksek kelime/s | 1M kelime maliyeti |
|---|---:|---:|---:|---:|
| **Bilge-9B-base** | **54,0** | 3.701 | **2.550** | **$0,22** |
| Qwen3-8B-Base | 34,9 | **3.820** | 1.501 | $0,37 |
| Gemma-2-9B | 28,6 | 2.314 | 1.016 | $0,55 |
| Turkish-Gemma-9B | 30,6 | 2.366 | 1.053 | $0,53 |
| Mergen-TR-Qwen3.5-9B | 38,5 | 3.405 | 1.518 | $0,37 |

Maliyet, A100 için saatlik 2 dolar varsayımıyla ve en yüksek verimde hesaplandı. Farklı bir kira bedelinde değerler aynı oranda değişir.

![Maliyet ve doğruluk](assets/maliyet_dogruluk.png)

## Tokenizer ve dil modelleme

![Kelime başına token ve karakter başına bit](assets/tokenizer_bpc.png)

## Çeviri (27B)

| Model | EN→TR BLEU | EN→TR chrF++ | TR→EN BLEU | EA-MT chrF++ | EA-MT M-ETA |
|---|---:|---:|---:|---:|---:|
| **Bilge-gemma3-27b-translate** | **23,0** | **54,1** | **34,1** | **70,3** | **43,9** |
| Gemma-3-27B-it | 21,5 | 53,1 | 31,5 | 66,6 | 34,0 |

BLEU ve EN→TR chrF++ değerleri WMT18 test setindendir. M-ETA, özel adların doğru çevrilme oranıdır.

## Bilge-9B'nin ağırlıkları başka bir modelden mi geliyor?

Bilge'nin dikkat matrisleri üç açık modelle karşılaştırıldı: Qwen3-8B-Base, DeepSeek-R1-0528-Qwen3-8B ve DeepSeek-R1-Distill-Llama-8B. Ortalama kosinüs benzerliği yaklaşık 0,0009, yani rastgele düzeyde. Aynı ölçüt, birbirinden türediği bilinen Qwen3 ile DeepSeek-R1-Qwen3 çiftinde 0,994 veriyor.

Bu sonuç, BİLGEM'in "sıfırdan eğitildi" beyanıyla tutarlı. Test yalnızca bu üç modeli kapsıyor; eğitim verisinin başka bir modelle üretilip üretilmediğini göstermez.

## Donanım ve yazılım

| GPU | Ne için kullanıldı |
|---|---|
| **NVIDIA A100 80GB PCIe** (tek GPU) | Tüm doğruluk, hız ve çeviri ölçümleri |
| **NVIDIA H200 NVL** (tek GPU) | Yalnızca ağırlık benzerliği analizi |

**Bu depoda H200 için hız ölçümü yoktur;** bütün token/s ve maliyet değerleri A100'e aittir. Deneyler İTÜ UHeM Altay kümesinde koşuldu. Yazılım: Python 3.12, vLLM 0.32.0, PyTorch 2.13.0 (CUDA 12.9), transformers 5.19.0.

## Yöntem

- **Doğruluk:** çoktan seçmeli görevlerde log-olabilirlik, GSM8K ve TinyMath'te greedy üretim. Few-shot örnekleri sabit tohumla bir kez seçildi ve her modele aynısı verildi.
- **Hız:** `vllm serve`, istek başına 256 çıkış tokenı, 1/4/16/64/128 eşzamanlı istek, önek önbelleği kapalı.
- **Setler:** ARC-C, GSM8K, HellaSwag, PIQA ve TinyMath BİLGEM'in yayımladığı Türkçe setlerdir. Kalan sekizi bağımsızdır: TurkishMMLU, MMLU-TR, Belebele, XCOPA, XNLI, Winogrande-TR, TruthfulQA-TR ve BBH-TR.

## Sınırlılıklar

- Türkçe setlerin bir kısmı makine çevirisidir ve çeviri hataları içerebilir.
- Test sorularının modellerin eğitim verisinde bulunup bulunmadığı denetlenemedi.
- Bilge-9B ham bir modeldir. Bu sonuçlar sohbet ya da talimat izleme başarısını ölçmez.
- Hız değerleri tek GPU'ya ve bu vLLM sürümüne özgüdür.

## Depo yapısı

```
paper/     makale (PDF ve LaTeX kaynağı)
results/   özet CSV'ler; model başına skorlar, soru düzeyinde tahminler, ham hız ölçümleri
code/      veri hazırlama, değerlendirme, hız ölçümü, analiz ve Slurm betikleri
assets/    README grafikleri
```

## Yeniden üretme

Tabloları ve grafikleri eldeki sonuçlardan üretmek için GPU gerekmez:

```bash
pip install pandas matplotlib numpy
python code/analyze.py
python code/make_readme_charts.py
```

Deneyleri baştan koşmak için Slurm'lü bir GPU kümesi ve Hugging Face erişimi gerekir. Bilge ve Gemma modellerinin koşullarını Hugging Face'te kabul edip `hf auth login` ile giriş yapın, ardından `code/slurm/*.sbatch` içindeki hesap ve bölüm adlarını kendi kümenize göre düzenleyin:

```bash
bash code/setup_env.sh
source code/env.sh && source venv/bin/activate
python code/prepare_data.py data
bash code/submit_all.sh
```

## Lisans ve atıf

Bu depodaki kod [MIT lisansı](LICENSE) ile sunulur.

Model ağırlıkları ve veri setleri bu depoda **yoktur**; her biri kendi lisansına tabidir. Çeviri çıktılarından kaynak ve referans metinler de çıkarılmıştır.

Bu bağımsız bir çalışmadır; TÜBİTAK BİLGEM, Alibaba veya Google ile bağlantısı yoktur ve onlar tarafından onaylanmamıştır.

```bibtex
@misc{onlu2026bilgebenchmark,
  title  = {Bilge-9B Türkçe LLM Benchmark'ı},
  author = {Önlü, Ahmet Önder},
  year   = {2026},
  url    = {https://github.com/Ahmet-Onder-Onlu/bilge-llm-benchmark}
}
```
