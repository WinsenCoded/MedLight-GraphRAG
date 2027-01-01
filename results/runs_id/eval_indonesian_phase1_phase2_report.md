# Evaluasi Live GPU MedLight-GraphRAG Bahasa Indonesia (Fase 1 vs Fase 2)

- **Model LLM:** `Qwen/Qwen3-8B`
- **GPU:** `Tesla V100-PCIE-32GB`

| Mode | Korpus Tier-2 | Akurasi UKMPPD (6 Soal) | Presisi Sitasi (10 Soal) | LLM Calls | Rata-rata Token | Latensi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fase 1 (Cross-Lingual Bridge)** | 551,349 Global EN | **6/6 (100.0%)** | **80.0%** | 2.0 | 4184.6 | 52.1 dtk |
| **Fase 2 (Native BGE-M3 + PNPK ID)** | 7 PNPK/PPK ID | **6/6 (100.0%)** | **90.0%** | 2.0 | 3756.5 | 38.15 dtk |

## Contoh Jawaban Long-Form Bahasa Indonesia (Fase 2 Native Multilingual)

### ID_LONG_01 (Sitasi: 100% | Calls: 2)

**Jawaban Klinis Langsung:**  
Tata laksana hipertensi lini pertama pada pasien dengan penyakit ginjal kronik (GGK) dan diabetes melitus tipe 2 adalah penggunaan golongan ACE inhibitor (misalnya kaptopril, lisinopril, ramipril) atau Angiotensin Receptor Blocker (ARB) (misalnya losartan, valsartan, candesartan). Kombinasi ACE inhibitor dan ARB secara bersamaan dikontraindikasikan karena risiko hiperkalemia dan gagal ginjal akut. Pemantauan kreatinin dan kalium serum wajib dilakukan. [T2:T2_c56b228b_c0001]

---

**Bukti Primer & Mekanisme Patofisiologi:**  
Pada pasien dengan diabetes melitus tipe 2 dan penyakit ginjal kronik (GGK), hipertensi merupakan faktor risiko utama untuk progresi kerusakan ginjal. Mekanisme patofisiologis utama melibatkan peningkatan tekanan intraglomerular yang menyebabkan hipoperfusi dan kerusakan glomerulus. ACE inhibitor dan ARB bekerja dengan menghambat sistem renin-angiotensin-aldosteron (RAAS), yang mengurangi tekanan intraglomerular, menurunkan proteinuria, dan melindungi fungsi ginjal. [T2:T2_c56b228b_c0001]

Dalam konteks ontologi UMLS, hipertensi (UMLS: Hypertensive disease) secara asosiatif terkait dengan penyakit ginjal kronik (UMLS: Chronic Kidney Diseases) dan diabetes melitus tipe 2 (UMLS: Diabetes Mellitus, Non-Insulin-Dependent). Keduanya memiliki hubungan kausal dan klinis yang saling memperparah progresi komplikasi. [T3:C0011860], [T3:C0020538], [T3:C1561643]

---

**Implikasi Klinis, Diagnosis Banding & Keamanan:**  
Pemilihan ACE inhibitor atau ARB pada pasien dengan GGK dan DM tipe 2 memiliki implikasi klinis signifikan karena efek nefroprotektifnya. Namun, penggunaan kedua obat ini secara bersamaan harus dihindari karena risiko hiperkalemia dan gagal ginjal akut. Pemantauan kreatinin dan kalium serum harus dilakukan secara rutin. [T2:T2_c56b228b_c0001]

**Kontraindikasi dan Peringatan Keamanan:**
- **Hiperkalemia:** ACE inhibitor dan ARB dapat meningkatkan kadar kalium serum, terutama pada pasien dengan GGK atau gangguan fungsi ginjal. [T2:T2_c56b228b_c0001]
- **Gagal Ginjal Akut:** Kombinasi ACE inhibitor dan ARB dapat menyebabkan penurunan filtrasi glomerulus dan gagal ginjal akut. [T2:T2_c56b228b_c0001]
- **Pemantauan Laboratorium:** Kreatinin dan kalium serum harus dipantau secara berkala, terutama pada pasien dengan fungsi ginjal yang sudah menurun. [T2:T2_c56b228b_c0001]
- **Interaksi Obat:** ACE inhibitor dan ARB tidak boleh digunakan bersamaan. [T2:T2_c56b228b_c0001]

**Tanda Bahaya (*Red Flags*):**
- Tanda-tanda gagal ginjal akut (peningkatan kreatinin, oliguria, edema).
- Tanda hiperkalemia (mual, lemas, aritmia, hipertensi refrakter).
- Tanda kerusakan ginjal akut (penurunan kreatinin clearance, peningkatan proteinuria).

**Batasan Bukti:**
- Rekomendasi ini didasarkan pada pedoman klinis otoritatif dan bukti klinis primer, namun pemantauan individual dan penyesuaian terapi tetap diperlukan berdasarkan respons pasien dan kondisi klinis. [T2:T2_c56b228b_c0001]

### ID_LONG_02 (Sitasi: 100% | Calls: 2)

**Jawaban Klinis Langsung:**  
Tanda bahaya (warning signs) pada Demam Berdarah Dengue (DBD) meliputi nyeri perut hebat, muntah persisten, akumulasi cairan klinis, perdarahan mukosa, letargi, pembesaran hepar >2 cm, serta peningkatan hematokrit disertai penurunan trombosit cepat (<100.000/uL). Prinsip penatalaksanaan awal DBD dengan tanda bahaya adalah resusitasi dan pemberian terapi cairan kristaloid isotonik intravena (Ringer Laktat atau NaCl 0,9%) secara titrasi ketat, disertai pemantauan hematokrit dan produksi urin. NSAID dan aspirin dikontraindikasikan karena meningkatkan risiko perdarahan [T2:T2_11c73d62_c0001].

---

**Bukti Primer & Mekanisme Patofisiologi:**  
Tanda bahaya DBD merupakan indikator klinis yang menunjukkan perkembangan kegawatdarurat dan risiko komplikasi berat, seperti syok dengue (dengue shock syndrome). Mekanisme patofisiologisnya melibatkan peningkatan permeabilitas vaskular akibat aktivasi sistem koagulasi dan respons imun yang berlebihan, yang menyebabkan kehilangan cairan intravaskular dan penurunan volume sirkulasi [T3:C0019100]. Peningkatan hematokrit dan penurunan trombosit cepat menunjukkan adanya perdarahan internal atau redistribusi darah akibat kebocoran vaskular.  

Dalam konteks ontologi UMLS, konsep "warning signs" didefinisikan sebagai indikator klinis yang digunakan untuk mengidentifikasi keadaan kritis dan memandu tindakan klinis darurat [T3:C0871598]. Tanda bahaya DBD termasuk dalam kategori "severe dengue" yang dikelompokkan dalam klasifikasi klinis berdasarkan tingkat keparahan dan risiko komplikasi [T3:C0019100].

---

**Implikasi Klinis, Diagnosis Banding & Keamanan:**  
Tanda bahaya DBD memerlukan penanganan segera karena risiko syok dan komplikasi fatal. Diagnosis banding yang perlu dipertimbangkan meliputi penyakit hemolitik, perdarahan gastrointestinal, dan penyakit vaskular lainnya. Penatalaksanaan awal harus berbasis resusitasi cairan intravena dengan kristaloid isotonik, pemantauan vital, dan pemantauan hematokrit serta trombosit secara berkala.  

Penggunaan NSAID dan aspirin harus dihindari karena dapat meningkatkan risiko perdarahan akibat penghambatan agregasi platelet [T2:T2_11c73d62_c0001]. Selain itu, pasien dengan tanda bahaya DBD perlu dipantau untuk tanda-tanda syok, seperti tekanan darah rendah, denyut nadi cepat, dan kesadaran menurun. Dalam kasus syok dengue, penatalaksanaan lebih lanjut melibatkan pemberian cairan intravena dalam jumlah besar dan evaluasi untuk transfusi darah jika diperlukan.  

Dalam konteks keamanan, pemantauan konsistensi cairan dan elektrolit sangat penting untuk mencegah over-resusitasi atau dehidrasi berlebihan. Selain itu, pasien dengan riwayat alergi terhadap obat-obatan tertentu atau kondisi medis komorbid harus diperhatikan secara khusus.

### ID_LONG_03 (Sitasi: 100% | Calls: 2)

**Jawaban Klinis Langsung:**  
Faktor risiko genetik APOE e4, pemeriksaan MRI otak, dan terapi penghambat kolinesterase memiliki peran penting dalam diagnosis, penegakan, dan pengelolaan penyakit Alzheimer. APOE e4 merupakan faktor risiko genetik utama, MRI digunakan untuk mengevaluasi atrofi struktur otak, dan penghambat kolinesterase digunakan sebagai terapi simptomatik untuk meningkatkan fungsi kolinergik.

---

**Bukti Primer & Mekanisme Patofisiologi:**  
Penyakit Alzheimer merupakan penyakit neurodegeneratif yang paling umum, ditandai oleh penurunan memori progresif, akumulasi plak beta-amiloid, dan neurofibrillary tangles [T2:T2_2608c59f_c0001]. Faktor risiko genetik utama adalah alel APOE e4, yang berperan dalam meningkatkan risiko pengembangan penyakit ini [T2:T2_2608c59f_c0001]. Alel ini berkontribusi pada proses patofisiologis melalui mekanisme yang melibatkan perubahan metabolisme lipid, peradangan, dan peningkatan agregasi protein beta-amiloid [T2:T2_2608c59f_c0001].

Pemeriksaan MRI otak merupakan alat diagnostik penting dalam mengevaluasi atrofi lobus temporal medial dan hipokampus, yang merupakan ciri khas penyakit Alzheimer [T2:T2_2608c59f_c0001]. MRI juga berguna untuk menyingkirkan penyebab lain dari gangguan kognitif, seperti demensia vaskular atau demensia Lewy body [T2:T2_2608c59f_c0001]. Dalam konteks ontologi UMLS, MRI termasuk dalam kategori "Diagnostic Procedure" yang digunakan untuk mengevaluasi struktur dan fungsi otak [T3:C0024485].

Terapi penghambat kolinesterase, seperti donepezil, rivastigmin, dan galantamin, bekerja dengan menghambat enzim kolinesterase, sehingga meningkatkan kadar asetilkolin di sinapsis kolinergik [T3:C0008425]. Asetilkolin adalah neurotransmiter yang berperan penting dalam fungsi kognitif, terutama di otak bagian temporal dan hipokampus yang terkena atrofi pada penyakit Alzheimer [T2:T2_2608c59f_c0001]. Dengan meningkatkan aktivitas kolinergik, terapi ini bertujuan untuk memperbaiki gejala kognitif seperti penurunan memori dan gangguan perhatian [T3:C0008425].

Dalam konteks ontologi UMLS, penghambat kolinesterase termasuk dalam kategori "Neurological Agents" yang digunakan untuk mengatasi gangguan fungsi kolinergik [T3:C0008425].

---

**Implikasi Klinis, Diagnosis Banding & Keamanan:**  
Pemahaman tentang faktor risiko genetik APOE e4 penting dalam penegakan diagnosis dini dan penilaian risiko penyakit Alzheimer, terutama pada individu dengan riwayat keluarga [T2:T2_2608c59f_c0001]. Namun, APOE e4 bukan merupakan penanda pasti penyakit, dan diagnosis harus didasarkan pada kriteria klinis dan neuroimaging [T2:T2_2608c59f_c0001].

Pemeriksaan MRI otak memberikan informasi struktural yang bermanfaat, tetapi tidak dapat menegakkan diagnosis secara pasti. MRI juga memiliki batasan dalam mendeteksi perubahan dini penyakit Alzheimer, sehingga harus dikombinasikan dengan penilaian klinis dan tes kognitif [T2:T2_2608c59f_c0001].

Terapi penghambat kolinesterase memiliki efikasi terbatas dalam memperbaiki gejala kognitif jangka panjang, tetapi efektif dalam mengurangi gejala akut seperti penurunan memori dan gangguan perhatian [T3:C0008425]. Penggunaan obat ini harus dipantau karena risiko efek samping seperti mual, muntah, diare, dan kejang [T3:C0008425]. Selain itu, terapi ini tidak efektif pada stadium lanjut penyakit Alzheimer, di mana kerusakan neurodegeneratif sudah tidak dapat dibalik [T2:T2_2608c59f_c0001].

Dalam konteks keamanan, terapi penghambat kolinesterase tidak memiliki kontraindikasi spesifik, tetapi harus dihindari pada pasien dengan riwayat gangguan pencernaan berat atau hipersensitivitas terhadap obat ini [T3:C0008425]. Selain itu, penggunaan obat ini harus disesuaikan dengan fungsi ginjal dan hati, karena beberapa obat dalam kategori ini memiliki potensi toksisitas organ [T3:C0008425].

Dengan demikian, faktor risiko genetik APOE, pemeriksaan MRI, dan terapi penghambat kolinesterase merupakan komponen penting dalam pendekatan klinis penyakit Alzheimer, yang harus diintegrasikan dengan penilaian klinis menyeluruh dan pendekatan terapi multidisiplin.

### ID_LONG_04 (Sitasi: 100% | Calls: 2)

**Jawaban Klinis Langsung:**  
Regimen OAT lini pertama untuk tuberkulosis (TB) paru dewasa adalah fase intensif 2 bulan dengan kombinasi RHZE (Rifampisin, Isoniazid, Pirazinamid, Etambutol) diikuti fase lanjutan 4 bulan dengan RH (Rifampisin dan Isoniazid). Efek samping utama yang wajib dipantau meliputi neuritis optik retrobulbar (dengan Etambutol), neuropati perifer (dengan Isoniazid), hiperurisemia/gout (dengan Pirazinamid), dan hepatotoksisitas (dengan Rifampisin dan Pirazinamid). Pemantauan secara berkala dan respons terhadap gejala klinis sangat penting untuk memastikan keamanan dan efektivitas terapi.

---

**Bukti Primer & Mekanisme Patofisiologi:**  
Regimen OAT lini pertama untuk TB paru dewasa mengikuti pedoman nasional yang menetapkan kombinasi RHZE selama 2 bulan fase intensif, diikuti dengan RH selama 4 bulan fase lanjutan [T2:T2_a44415e5_c0001]. Kombinasi ini bertujuan untuk memastikan eradikasi Mycobacterium tuberculosis dengan meminimalkan risiko resistensi obat. Mekanisme aksi masing-masing obat dalam regimen ini berbeda: Rifampisin menghambat sintesis RNA melalui penghambatan enzim DNA-dependent RNA polymerase, Isoniazid menghambat sintesis asam lemak bakteri, Pirazinamid menghambat sintesis asam lemak dalam kondisi anaerob, dan Etambutol menghambat sintesis dinding sel bakteri [T3:C0034239], [T3:C0035608], [T3:C0022209].

Efek samping utama yang wajib dipantau terkait dengan mekanisme farmakologis dan toksisitas obat. Etambutol dapat menyebabkan neuritis optik retrobulbar karena penghambatan metabolisme asam lemak dan gangguan pada saraf optik [T2:T2_a44415e5_c0001]. Isoniazid menyebabkan neuropati perifer karena penghambatan sintesis asam lemak, yang dapat dicegah dengan suplementasi piridoksin (vitamin B6) [T2:T2_a44415e5_c0001]. Pirazinamid menyebabkan hiperurisemia karena penghambatan ekskresi asam urat, yang berisiko meningkatkan risiko gout [T2:T2_a44415e5_c0001], [T3:C0034239]. Rifampisin menyebabkan urin berwarna kemerahan karena metabolisme obat dan induksi enzim CYP450, yang dapat memengaruhi metabolisme obat lain [T2:T2_a44415e5_c0001], [T3:C0035608].

Dalam konteks ontologi UMLS, Pirazinamid merupakan antibakteri yang berasal dari asam nikotinat, digunakan sebagai tuberkulostatik, dan memiliki hubungan dengan risiko gout [T3:C0034239]. Rifampisin merupakan turunan semi sintetik dari rifamisin, dengan aktivitas antibakteri luas, dan merupakan komponen utama dalam kombinasi OAT [T3:C0035608]. Isoniazid merupakan agen antibakteri yang digunakan utama sebagai tuberkulostatik, dengan mekanisme penghambatan sintesis asam lemak [T3:C0022209].

---

**Implikasi Klinis, Diagnosis Banding & Keamanan:**  
Regimen OAT lini pertama harus diberikan secara ketat dengan pemantauan efek samping yang berkala, terutama pada pasien dengan risiko komorbiditas seperti gout, penyakit hati, atau gangguan fungsi ginjal. Pemantauan hematokrit, kadar kalium, dan fungsi hati sangat penting untuk mengidentifikasi tanda bahaya seperti hepatotoksisitas atau anemia hemolitik [T2:T2_a44415e5_c0001]. Selain itu, pasien yang sedang menggunakan obat PDE-5 inhibitor seperti sildenafil atau tadalafil harus dihindari penggunaan nitrat karena risiko hipotensi refrakter berat [T2:T2_f195ed89_c0001].

Dalam konteks keamanan, kombinasi obat dalam OAT harus diberikan dengan hati-hati, terutama pada pasien dengan riwayat alergi, gangguan fungsi ginjal, atau riwayat penyakit hati. Pemantauan klinis rutin dan evaluasi gejala seperti penurunan penglihatan, nyeri perifer, atau gejala gout harus dilakukan secara berkala. Jika terjadi efek samping berat, terapi harus dihentikan atau diubah sesuai dengan rekomendasi pedoman klinis [T2:T2_a44415e5_c0001], [T3:C0034239], [T3:C0035608], [T3:C0022209].

Dalam praktik klinis, pemahaman tentang mekanisme patofisiologi dan efek samping obat OAT sangat penting untuk memastikan terapi yang aman dan efektif, serta mengurangi risiko komplikasi serius.
