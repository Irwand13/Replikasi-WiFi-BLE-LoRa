# Replikasi Perbandingan Sinyal Wi-Fi, BLE, dan LoRa untuk Lokalisasi Indoor

Replikasi simulasi artikel Adjedjou, Zerioul, Ahriz, Garcia & Terré (2026),
"A comparative analysis of Wi-Fi, BLE and LoRa signal characteristics for
indoor environments: Evaluation in context of localization systems",
Ad Hoc Networks vol. 188, art. 104231.
DOI: https://doi.org/10.1016/j.adhoc.2026.104231

Tugas Metode Penelitian — Irwanda Agus Syahputra (202410370110245),
Informatika, Fakultas Teknik, Universitas Muhammadiyah Malang.

## Isi

- `Replikasi_WiFi_BLE_LoRa_Irwanda_202410370110245.ipynb` — notebook utama
  (siap dibuka di Google Colab) dengan output tertanam.
- `simulasi.py` — kode simulasi yang sama dalam bentuk skrip Python.

## Metode

Simulasi model log-distance path loss pada denah indoor 20 x 10 m (200 m2)
multi-ruangan dengan redaman dinding: 4 access point Wi-Fi, 6 beacon BLE,
4 gateway LoRa. Data fingerprint grid 1 m (200 titik x 5 sampel = 1.000 data
latih per teknologi), 200 titik uji acak, lokalisasi fingerprinting dengan
MLPRegressor (scikit-learn) per teknologi dan fusi Wi-Fi+LoRa.

Catatan: ini replikasi berbasis simulasi dengan parameter asumsi yang
dinyatakan terbuka di laporan, bukan pengukuran hardware seperti jurnal asli.

## Hasil utama (error lokalisasi rata-rata)

| Teknologi | Error rata-rata |
| --- | --- |
| Fusi Wi-Fi+LoRa | 1,392 m |
| Wi-Fi | 1,508 m |
| LoRa | 1,714 m |
| BLE | 2,680 m |

Missing rate: Wi-Fi 2,01%, LoRa 4,92%, BLE 18,15%.
