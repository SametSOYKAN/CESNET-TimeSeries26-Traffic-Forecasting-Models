# Data source and attribution

**CESNET-TimeSeries26** was created by Josef Koumar, Karel Hynek, Kamil Jeřábek and Pavel Šiška. The source for this study is their 2026 Zenodo dataset, [CESNET-TimeSeries26: A Multi-Year Network Traffic Time Series Dataset for Annual Seasonality, Concept Drift, and Long-Term Anomaly Detection](https://doi.org/10.5281/zenodo.21945629). The [catalog record for this DOI](https://datasetcatalog.nlm.nih.gov/dataset?q=0003367328) lists [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## What was selected or changed

- The original HDF5 collections are not included. The study uses pseudonymous institution identifiers. The identifiers are retained to allow paired comparisons.
- [The 15-day extract](paper/supplement/S3_I26_15.csv) contains dates, counts of flows, packets and bytes for institution 26, with a rank and two derived ratios. These observations were selected from the daily institution data and ordered by date. [The associated medians](paper/supplement/S3_daily_medians.csv) summarize the two periods. The study also reports selected counts and ratios in the supplement.
- [Analytical inputs](paper/inputs/) include masks, institution-level metrics, forecast origin dates, model comparisons and training summaries. They reflect the study's selection rules and calculations. These materials do not provide the complete traffic histories or fitted models.

The [repository software license](LICENSE) covers the original research code only. Its commercial-use restriction does not change the rights attached to CESNET data. The software license does not grant rights to the paper, figures or supplementary tables. The source attribution does not imply endorsement of this work.

## Türkçe

Günlük kurum verisinden Kurum 26 için seçilen 15 günlük akış, paket ve bayt sayıları tarih sırasına konmuş, sıralama ve iki oran eklenmiştir. Diğer dosyalarda uygunluk maskeleri, takma kurum numaraları, dönem özetleri ve hesaplanmış ölçütler bulunur. Tam HDF5 koleksiyonları ve eğitilmiş modeller depoda yer almaz. CESNET verisinin kaynağı ve CC BY 4.0 koşulları yukarıda belirtilmiştir. Kod lisansındaki ticari kullanım kısıtı, kaynak verinin lisansını değiştirmez.
