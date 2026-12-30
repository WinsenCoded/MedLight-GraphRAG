# Evaluasi Live GPU MedLight-GraphRAG Bahasa Indonesia (Fase 1 vs Fase 2)

- **Model LLM:** `Qwen/Qwen3-8B`
- **GPU:** `Tesla V100-PCIE-32GB`

| Mode | Korpus Tier-2 | Akurasi UKMPPD (6 Soal) | Presisi Sitasi (10 Soal) | LLM Calls | Rata-rata Token | Latensi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fase 1 (Cross-Lingual Bridge)** | 551,349 Global EN | **6/6 (100.0%)** | **100.0%** | 2.0 | 4190.7 | 53.3 dtk |
| **Fase 2 (Native BGE-M3 + PNPK ID)** | 7 PNPK/PPK ID | **6/6 (100.0%)** | **70.0%** | 2.0 | 3755.2 | 38.92 dtk |

## Contoh Jawaban Long-Form Bahasa Indonesia (Fase 2 Native Multilingual)

### ID_LONG_01 (Sitasi: 100% | Calls: 2)

**Jawaban Klinis Langsung:**  
Tata laksana hipertensi lini pertama pada pasien dengan penyakit ginjal kronik (GGK) dan diabetes melitus tipe 2 adalah penggunaan golongan ACE inhibitor (misalnya kaptopril, lisinopril, ramipril) atau Angiotensin Receptor Blocker (ARB) (misalnya losartan, valsartan, candesartan). Kombinasi ACE inhibitor dan ARB secara bersamaan dikontraindikasikan karena risiko hiperkalemia dan gagal ginjal akut. Pemantauan kreatinin dan kalium serum wajib dilakukan [T2:T2_c56b228b_c0001].

---

**Bukti Primer & Mekanisme Patofisiologi:**  
Pada pasien dengan diabetes melitus tipe 2 dan penyakit ginjal kronik (GGK), hipertensi merupakan faktor risiko utama untuk progresi kerusakan ginjal. Mekanisme patofisiologis utama melibatkan peningkatan tekanan intraglomerular yang menyebabkan hipoperfusi dan kerusakan glomerulus. ACE inhibitor dan ARB bekerja dengan menghambat sistem renin-angiotensin-aldosteron (RAAS), yang mengurangi tekanan intraglomerular, menurunkan proteinuria, dan melindungi fungsi ginjal [T2:T2_c56b228b_c0001].

Dari perspektif ontologi UMLS, hipertensi (UMLS: Hypertensive disease) secara asosiatif terkait dengan penyakit ginjal kronik (UMLS: Chronic Kidney Diseases) dan diabetes melitus tipe 2 (UMLS: Diabetes Mellitus, Non-Insulin-Dependent). Keduanya memiliki hubungan kausal dan klinis yang saling memperparah progresi komplikasi [T3:C0011860], [T3:C0020538], [T3:C1561643].

---

**Implikasi Klinis, Diagnosis Banding & Keamanan:**  
Pemilihan ACE inhibitor atau ARB pada pasien dengan GGK dan DM tipe 2 memiliki implikasi klinis signifikan karena efek nefroprotektifnya. Namun, terdapat peringatan keamanan penting:

1. **Kontraindikasi Kombinasi ACE Inhibitor dan ARB:** Kombinasi kedua obat ini secara bersamaan dikontraindikasikan karena risiko hiperkalemia dan gagal ginjal akut [T2:T2_c56b228b_c0001].
2. **Pemantauan Laboratorium:** Pasien harus dipantau secara rutin terhadap kadar kreatinin dan kalium serum untuk mendeteksi perubahan fungsi ginjal dan elektrolit [T2:T2_c56b228b_c0001].
3. **Ketidakcocokan dengan PDE-5 Inhibitor:** Meskipun tidak langsung terkait dengan hipertensi, pasien yang menggunakan penghambat fosfodiesterase-5 (PDE-5 inhibitor) seperti sildenafil atau tadalafil harus dihindari penggunaan nitrat (misalnya nitrogliserin) karena risiko hipotensi refrakter berat [T2:T2_f195ed89_c0001].
4. **Keterbatasan Bukti:** Meskipun ACE inhibitor dan ARB direkomendasikan sebagai lini pertama, bukti klinis untuk efektivitasnya pada pasien dengan GGK dan DM tipe 2 bersifat kuat berdasarkan pedoman klinis otoritatif [T2:T2_c56b228b_c0001].

Dengan demikian, tata laksana hipertensi pada pasien dengan GGK dan DM tipe 2 harus dilakukan secara hati-hati, dengan pemantauan yang ketat dan pemilihan obat yang sesuai dengan profil risiko pasien.

### ID_LONG_02 (Sitasi: 100% | Calls: 2)

**Jawaban Klinis Langsung:**  
Tanda bahaya (warning signs) pada Demam Berdarah Dengue (DBD) meliputi nyeri perut hebat, muntah persisten, akumulasi cairan klinis, perdarahan mukosa, letargi, pembesaran hepar >2 cm, serta peningkatan hematokrit disertai penurunan trombosit cepat (<100.000/uL). Prinsip penatalaksanaan awal DBD dengan tanda bahaya adalah resusitasi dan pemberian terapi cairan kristaloid isotonik intravena (Ringer Laktat atau NaCl 0,9%) secara titrasi ketat, disertai pemantauan hematokrit dan produksi urin.

---

**Bukti Primer & Mekanisme Patofisiologi:**  
Tanda bahaya DBD merupakan indikator klinis yang menunjukkan perkembangan kegawatdarurat dan risiko komplikasi berat, termasuk gagal sirkulasi dan perdarahan internal. Mekanisme patofisiologisnya melibatkan peningkatan permeabilitas vaskular akibat aktivasi sistem koagulasi dan respons imun berlebihan, yang menyebabkan kebocoran plasma dan penurunan volume sirkulasi efektif. Penurunan trombosit (<100.000/uL) dan peningkatan hematokrit menunjukkan adanya perdarahan kapiler dan peningkatan konsentrasi sel darah merah akibat kehilangan cairan.  

Dalam konteks ontologi klinis, tanda bahaya DBD didefinisikan sebagai konsep klinis yang terkait dengan kegawatdarurat dan memerlukan intervensi segera, seperti yang tercatat dalam UMLS dengan relasi "use->Warnings" [T3:C0871598]. Selain itu, konsep "Severe Dengue" dalam UMLS mencakup tanda bahaya seperti nyeri perut hebat dan perdarahan mukosa, serta keterkaitan dengan gejala syok (grades III dan IV) yang disebut Dengue Shock Syndrome [T3:C0019100].  

Penatalaksanaan awal DBD dengan tanda bahaya berdasarkan bukti klinis dan pedoman nasional menekankan resusitasi cairan intravena untuk memperbaiki perfusi jaringan dan mencegah syok. Terapi cairan kristaloid isotonik seperti Ringer Laktat atau NaCl 0,9% diberikan secara titrasi ketat untuk menghindari over-resusitasi yang dapat memperburuk edema paru atau edema cairan. Pemantauan hematokrit dan produksi urin sangat penting untuk mengevaluasi respons terapi dan menghindari komplikasi seperti gagal jantung atau gagal ginjal.

---

**Implikasi Klinis, Diagnosis Banding & Keamanan:**  
Tanda bahaya DBD memerlukan penanganan segera karena risiko komplikasi berat seperti syok, perdarahan internal, dan gagal organ. Diagnosis banding yang perlu dipertimbangkan termasuk penyakit hemolitik, penyakit vaskular, dan penyakit inflamasi akut.  

Dalam penatalaksanaan, penting untuk menghindari penggunaan NSAID dan aspirin karena dapat meningkatkan risiko perdarahan [T2:T2_11c73d62_c0001]. Selain itu, pemantauan hematokrit dan trombosit secara berkala diperlukan untuk menilai respons terapi dan mengidentifikasi tanda-tanda perdarahan lebih lanjut.  

Dalam konteks keamanan, terapi cairan harus diberikan secara hati-hati untuk mencegah over-resusitasi, terutama pada pasien dengan edema paru atau gagal jantung. Pemantauan tekanan darah, frekuensi napas, dan produksi urin harus dilakukan secara rutin.  

Kesimpulan, tanda bahaya DBD adalah indikator klinis yang menunjukkan kegawatdarurat dan memerlukan penatalaksanaan intensif berdasarkan pedoman nasional dan bukti klinis yang terkini. Penanganan awal yang tepat dan cepat sangat kritis untuk mengurangi morbiditas dan mortalitas pada pasien DBD berat.

### ID_LONG_03 (Sitasi: 100% | Calls: 2)

**Jawaban Klinis Langsung:**  
Faktor risiko genetik APOE e4, pemeriksaan MRI otak, dan terapi penghambat kolinesterase memiliki peran penting dalam diagnosis, penegakan, dan pengelolaan penyakit Alzheimer. APOE e4 merupakan faktor risiko genetik utama, MRI digunakan untuk mengevaluasi atrofi struktur otak, dan penghambat kolinesterase digunakan sebagai terapi simptomatik untuk meningkatkan fungsi kolinergik.

---

**Bukti Primer & Mekanisme Patofisiologi:**  
Penyakit Alzheimer merupakan penyakit neurodegeneratif yang paling umum, ditandai oleh penurunan memori progresif, akumulasi plak beta-amiloid, dan neurofibrillary tangles [T2:T2_2608c59f_c0001]. Faktor risiko genetik utama adalah alel APOE e4, yang berperan dalam meningkatkan risiko pengembangan penyakit ini. APOE e4 diketahui memengaruhi metabolisme beta-amiloid, mempercepat agregasi plak dan mengurangi kemampuan otak untuk membersihkannya [T2:T2_2608c59f_c0001].  

Pemeriksaan MRI otak merupakan alat diagnostik penting dalam mengevaluasi atrofi lobus temporal medial dan hipokampus, yang merupakan ciri khas penyakit Alzheimer [T2:T2_2608c59f_c0001]. MRI juga berguna untuk menyingkirkan penyebab lain dari gangguan kognitif, seperti demensia vaskular atau demensia Lewy body. Dalam ontologi UMLS, MRI termasuk dalam kategori "Diagnostic Procedure" yang berfungsi sebagai metode non-invasif untuk mengevaluasi struktur otak [T3:C0024485].  

Terapi penghambat kolinesterase, seperti donepezil, rivastigmin, dan galantamin, digunakan untuk meningkatkan kadar asetilkolin di sinapsis kolinergik. Penghambatan enzim kolinesterase mengurangi degradasi asetilkolin, sehingga meningkatkan aktivitas sistem saraf kolinergik yang terganggu pada penyakit Alzheimer [T3:C0008425]. Mekanisme ini berdasarkan prinsip bahwa asetilkolin, neurotransmiter utama di sistem saraf kolinergik, dihidrolisis oleh kolinesterase, dan penghambatan enzim ini memperpanjang waktu aksi asetilkolin [T3:C0008425]. Dalam ontologi UMLS, penghambat kolinesterase termasuk dalam kategori "Neurological Agents" yang berfungsi untuk memperkuat respons kolinergik [T3:C0008425].

---

**Implikasi Klinis, Diagnosis Banding & Keamanan:**  
Pemahaman tentang APOE e4 penting dalam penilaian risiko penyakit Alzheimer, terutama pada individu dengan riwayat keluarga. Namun, APOE e4 bukan merupakan penanda pasti penyakit, dan diagnosis harus didasarkan pada kriteria klinis dan neuroimaging. MRI otak memberikan informasi struktural yang berguna, tetapi tidak dapat menegakkan diagnosis secara pasti, karena beberapa kondisi lain dapat menyebabkan atrofi otak.  

Terapi penghambat kolinesterase memiliki efikasi simptomatik, tetapi tidak memperlambat progresi penyakit. Efek samping yang mungkin terjadi termasuk mual, muntah, diare, dan kejang. Penggunaan obat ini harus dipantau secara berkala, terutama pada pasien dengan riwayat gangguan pencernaan atau hipersensitivitas.  

Dalam konteks keamanan, tidak ada kontraindikasi spesifik untuk penggunaan penghambat kolinesterase, tetapi perlu diperhatikan interaksi obat dan efek samping yang mungkin terjadi. Selain itu, diagnosis banding seperti demensia vaskular, demensia Lewy body, dan demensia frontotemporal harus dipertimbangkan dalam penegakan diagnosis.  

Dengan demikian, faktor risiko genetik APOE, pemeriksaan MRI, dan terapi penghambat kolinesterase merupakan komponen penting dalam pendekatan klinis penyakit Alzheimer, yang harus diintegrasikan dalam penilaian, diagnosis, dan pengelolaan pasien secara menyeluruh.

### ID_LONG_04 (Sitasi: 0% | Calls: 2)

**Jawaban Klinis Langsung:**  
Regimen OAT lini pertama untuk tuberkulosis (TB) paru dewasa adalah fase intensif 2 bulan dengan kombinasi RHZE (Rifampisin, Isoniazid, Pirazinamid, Etambutol) diikuti fase lanjutan 4 bulan dengan RH (Rifampisin dan Isoniazid). Efek samping utama yang wajib dipantau meliputi neuritis optik retrobulbar (dengan Etambutol), neuropati perifer (dengan Isoniazid), hiperurisemia/gout (dengan Pirazinamid), dan hepatotoksisitas (dengan Rifampisin dan Pirazinamid).

---

**Bukti Primer & Mekanisme Patofisiologi:**  
Regimen OAT lini pertama untuk TB paru dewasa mengikuti pedoman nasional yang menekankan penggunaan kombinasi obat yang efektif dan aman untuk mengurangi risiko resistensi bakteri. Fase intensif menggunakan empat obat: Rifampisin (R), Isoniazid (H), Pirazinamid (Z), dan Etambutol (E), yang bekerja secara sinergis untuk menghambat pertumbuhan *Mycobacterium tuberculosis* melalui mekanisme berbeda. Rifampisin menghambat enzim DNA-dependent RNA polymerase, Isoniazid menghambat sintesis asam lemak, Pirazinamid menghambat sintesis asam lemak dalam bakteri yang beristirahat, dan Etambutol menghambat sintesis dinding sel bakteri.

Efek samping utama yang wajib dipantau terkait dengan mekanisme farmakologis masing-masing obat. Etambutol dapat menyebabkan neuritis optik retrobulbar karena penghambatan metabolisme asam lemak yang berperan dalam penglihatan. Isoniazid menyebabkan neuropati perifer karena penghambatan sintesis asam lemak, yang dapat dicegah dengan suplementasi piridoksin (vitamin B6). Pirazinamid menyebabkan hiperurisemia karena penghambatan ekskresi asam urat, yang berisiko meningkatkan risiko gout. Rifampisin menyebabkan urin berwarna kemerahan karena metabolisme obat dan induksi enzim CYP450, yang dapat memengaruhi metabolisme obat lain.

Dari perspektif ontologi UMLS, Pirazinamid (E3) merupakan antibakteri yang berasal dari asam nikotinat, digunakan sebagai tuberkulostatik, dan dikontraindikasikan pada pasien gout. Rifampisin (E4) adalah turunan semi sintetik dari rifamisin, menghambat RNA polymerase, dan merupakan komponen utama dari kombinasi OAT. Isoniazid (E5) merupakan penghambat sintesis asam lemak, yang merupakan mekanisme utama dalam pengobatan TB.

---

**Implikasi Klinis, Diagnosis Banding & Keamanan:**  
Regimen OAT lini pertama harus diberikan secara ketat sesuai pedoman nasional, dengan pemantauan efek samping yang rutin. Pasien harus diberi edukasi tentang gejala efek samping yang perlu dilaporkan segera, seperti penurunan penglihatan, nyeri perifer, atau gejala gout. Suplementasi piridoksin (vitamin B6) dianjurkan untuk mencegah neuropati perifer akibat Isoniazid.

Kontraindikasi dan peringatan keamanan meliputi:  
- Etambutol dikontraindikasikan pada pasien dengan gangguan fungsi ginjal berat karena risiko akumulasi obat.  
- Isoniazid dikontraindikasikan pada pasien dengan defisiensi vitamin B6 atau gangguan fungsi hati.  
- Pirazinamid dikontraindikasikan pada pasien gout atau dengan riwayat penyakit ginjal kronik karena risiko hiperurisemia.  
- Rifampisin dapat berinteraksi dengan berbagai obat lain melalui induksi enzim CYP450, sehingga pemantauan interaksi obat penting.  

Pada pasien dengan penyakit komorbid seperti diabetes melitus atau penyakit ginjal kronik, pemantauan fungsi ginjal dan hati harus dilakukan secara rutin. Selain itu, pasien yang sedang menggunakan obat PDE-5 inhibitor (seperti sildenafil) harus dihindari penggunaan nitrat karena risiko hipotensi refrakter berat.  

Dalam konteks diagnosis banding, efek samping OAT dapat menyerupai gejala penyakit lain seperti gangguan neurologis, gangguan ginjal, atau gout, sehingga evaluasi klinis yang menyeluruh diperlukan untuk membedakan penyebab gejala. Pemantauan hematokrit dan kadar kalium juga penting, terutama pada pasien dengan risiko penyakit ginjal kronik.
