import random


"""
Kumpulan fungsi bantu untuk Genetic Algorithm pada masalah knapsack.

Representasi kromosom:
- Setiap kromosom berupa list angka 0 dan 1.
- Posisi gen mengikuti urutan data barang.
- Nilai 1 berarti barang dipilih, nilai 0 berarti barang tidak dipilih.

Aturan fitness:
- Fitness adalah total nilai/harga barang yang dipilih.
- Jika total bobot melebihi kapasitas tas, fitness dibuat 0 sebagai penalti.
"""


def inisialisasi_populasi(jumlah_populasi, jumlah_gen):
    """
    Membuat populasi awal secara acak.

    Parameter:
    - jumlah_populasi: banyaknya kromosom/solusi kandidat.
    - jumlah_gen: panjang kromosom, biasanya sama dengan jumlah barang.

    Return:
    - List berisi beberapa kromosom biner, misalnya [[1, 0, 1], [0, 1, 0]].
    """
    populasi = []
    for i in range(jumlah_populasi):
        # Satu kromosom adalah satu solusi kandidat.
        kromosom = [random.randint(0, 1) for _ in range(jumlah_gen)]
        populasi.append(kromosom)
    return populasi


def roulette_wheel_selection(populasi, fitness_populasi):
    """
    Memilih satu parent memakai metode Roulette Wheel Selection.

    Kromosom dengan fitness lebih besar memiliki peluang lebih besar untuk
    terpilih. Fungsi ini juga mengembalikan index parent agar pemanggil bisa
    melacak individu mana yang terpilih dari populasi.

    Parameter:
    - populasi: daftar kromosom kandidat.
    - fitness_populasi: daftar nilai fitness untuk tiap kromosom.

    Return:
    - Tuple (kromosom_terpilih, index_kromosom).
    """
    total_fitness = sum(fitness_populasi)

    # Jika semua fitness 0, pemilihan berbasis peluang fitness tidak bisa
    # dilakukan. Karena itu parent dipilih acak agar algoritma tetap berjalan.
    if total_fitness == 0:
        idx = random.randrange(len(populasi))
        return populasi[idx], idx

    # Ubah fitness menjadi probabilitas. Total semua probabilitas = 1.
    probabilitas = [fitness / total_fitness for fitness in fitness_populasi]

    # Probabilitas kumulatif dipakai untuk menentukan area "roda roulette".
    kumulatif_prob = []
    kumulatif = 0
    for p in probabilitas:
        kumulatif += p
        kumulatif_prob.append(kumulatif)

    r = random.random()
    for i, kum_prob in enumerate(kumulatif_prob):
        if r <= kum_prob:
            return populasi[i], i

    return populasi[-1], len(populasi) - 1


def one_point_crossover(parent1, parent2):
    """
    Melakukan one-point crossover pada dua parent.

    Satu titik potong dipilih secara acak. Bagian kanan dari kedua parent
    kemudian ditukar untuk membentuk dua anak baru.

    Parameter:
    - parent1, parent2: dua kromosom dengan panjang yang sama.

    Return:
    - Tuple (anak1, anak2).
    """
    # Titik potong tidak boleh di posisi 0 agar gen dari kedua parent terpakai.
    titik_potong = random.randint(1, len(parent1) - 1)
    anak1 = parent1[:titik_potong] + parent2[titik_potong:]
    anak2 = parent2[:titik_potong] + parent1[titik_potong:]
    return anak1, anak2


def swap_mutation(kromosom):
    """
    Melakukan mutasi dengan menukar posisi dua gen.

    Pada kromosom biner, swap mutation menjaga jumlah angka 1 tetap sama,
    tetapi posisi barang yang dipilih bisa berubah.

    Parameter:
    - kromosom: list gen biner yang akan dimutasi.

    Return:
    - Kromosom baru hasil mutasi.
    """
    kromosom = list(kromosom)
    posisi1, posisi2 = random.sample(range(len(kromosom)), 2)
    kromosom[posisi1], kromosom[posisi2] = kromosom[posisi2], kromosom[posisi1]
    return kromosom


def hitung_fitness(kromosom, barang, kapasitas_tas):
    """
    Menghitung nilai fitness sebuah kromosom.

    Format data barang yang diharapkan:
    - barang[i][0] = nama barang
    - barang[i][1] = nilai/harga barang
    - barang[i][2] = bobot barang

    Parameter:
    - kromosom: list 0/1 yang menentukan barang dipilih atau tidak.
    - barang: list data barang dengan format di atas.
    - kapasitas_tas: batas maksimum total bobot.

    Return:
    - Total nilai barang jika bobot masih muat.
    - 0 jika total bobot melebihi kapasitas_tas.
    """
    total_harga = 0
    total_bobot = 0

    # Gen bernilai 1 berarti barang pada index yang sama ikut dipilih.
    for i in range(len(kromosom)):
        if kromosom[i] == 1:
            total_harga += barang[i][1]
            total_bobot += barang[i][2]

    if total_bobot > kapasitas_tas:
        return 0
    else:
        return total_harga
