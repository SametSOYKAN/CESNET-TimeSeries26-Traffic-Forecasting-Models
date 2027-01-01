CESNET-TimeSeries26   /   Supplementary data • Ek veriler
Samet Soykan and Filiz Ersöz

EN
The two language versions use the same numerical files. Tables S1–S5 are separate from the main paper. Use the English manuscript and the English supplemental PDF for an English submission. The Turkish text is intended for author and advisor review.

S1_S2_112.tsv includes 42 + 14 paired tests per target. A = family 42, B = family 14. The row field gives the number within the family. GUN means daily and HAFTA means weekly. code_A and ref are the reference, code_B and cmp the comparator. ort_fark is comparator minus reference macro MAE in flows. p_wilcoxon and p_holm_hedef give the two-sided raw and within-target adjusted values. Four comparisons recur in both families. These are exploratory comparisons.

S3_I26_15.csv lists the 15 highest institution 26 training observations by UTC date. Packet and byte ratios are calculated per day. S3_daily_medians.csv summarizes 15 and 616 days. S3_cap.tsv compares the cap and refitting interventions. For S3_refit.tsv use period = Test and exclusion = masked. The additional padded rows concern a wider interval and are not pooled with the 15-day analysis.
S4_macro.csv includes additional unrounded scores for 37 fixed configurations. For S5_validation.csv, epoch 0 denotes nonneural fits. Selection uses the daily score for epoch 8 (or 0). The secondary epoch 4 check is separate. S5_test.csv contains the fixed CPU run and selected settings. One record suffices when the selected setting is the reference. S5_checkpoints.csv compares epochs 4 and 8 at 0.001.
Data source: CESNET-TimeSeries26, https://doi.org/10.5281/zenodo.21945629. See the article for the protocol and references.

TR
İki dilde aynı sayısal dosyalar kullanılır. Ek tablolar ana metinden ayrıdır. S1_S2_112.tsv dosyasında family = 42 A ailesini, family = 14 B ailesini gösterir. row aile içindeki satır numarasıdır. GUN günlük, HAFTA haftalık hedeftir. code_A referans, code_B karşılaştırılan modeldir. ort_fark karşılaştırılan modelden referansın makro MAE’si çıkarılarak bulunur. p_wilcoxon ham, p_holm_hedef ilgili hedef ve aile içinde düzeltilmiş p değeridir.

S3_I26_15.csv dosyasında Kurum 26’nın en yüksek 15 eğitim değeri tarih sırasındadır. S3_refit.tsv dosyasında makaledeki 15 günlük dışlama için period = Test ve exclusion = masked satırlarını kullanın. S4 ana karşılaştırmaya, S5 sonradan yapılan seçime aittir. CPU ve L4 sonuçları ayrı tutulmuştur. TSV dosyalarında alan ayırıcı sekme, CSV dosyalarında virgül, tüm dosyalarda ondalık ayırıcı noktadır.
