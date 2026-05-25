import random
import matplotlib.pyplot as plt
import numpy as np

from Lib import (
    hitung_fitness,
    inisialisasi_populasi,
    one_point_crossover,
    roulette_wheel_selection,
    swap_mutation,
)

# barang = [("Barang1", 60, 10), ("Barang2", 100, 20), ("Barang3", 120, 30),
        #   ("Barang4", 90, 25), ("Barang5", 69, 11), ("Barang6", 70, 9),
        #   ("Barang7", 80, 15), ("Barang8", 90, 10), ("Barang9", 25, 3)]


barang =   [("Barang1", 30, 5), ("Barang2", 40, 4), ("Barang3", 30, 15),
            ("Barang4", 50, 3), ("Barang5", 35, 7)]



"""
Program utama untuk menjalankan Genetic Algorithm pada masalah knapsack.

Format data barang yang dibutuhkan:
barang = [
    ("Nama Barang", nilai_harga, bobot),
    ...
]

Catatan penting:
- Fungsi run_ga memakai variabel global bernama `barang`.
- Satu gen mewakili satu barang pada index yang sama.
- Gen bernilai 1 berarti barang dipilih, gen bernilai 0 berarti tidak dipilih.
- prob_crossover dan prob_mutasi memakai nilai 0 sampai 1.
"""


def run_ga(jumlah_generasi, jumlah_populasi, prob_crossover, prob_mutasi, kapasitas_tas):
    """
    Menjalankan Genetic Algorithm dan menampilkan grafik perkembangan fitness.

    Parameter:
    - jumlah_generasi: jumlah iterasi evolusi yang akan dijalankan.
    - jumlah_populasi: jumlah kromosom/solusi kandidat dalam setiap generasi.
    - prob_crossover: peluang dua parent melakukan crossover.
    - prob_mutasi: peluang setiap anak mengalami mutasi.
    - kapasitas_tas: batas maksimum total bobot barang yang boleh dipilih.

    Output:
    - Grafik fitness terbaik, terburuk, dan rata-rata per generasi.
    - Daftar barang terbaik yang ditemukan oleh algoritma.
    """
    # Panjang kromosom harus sama dengan jumlah barang.
    jumlah_gen = len(barang)

    # Populasi awal dibuat acak, lalu langsung dihitung fitness-nya.
    populasi = inisialisasi_populasi(jumlah_populasi, jumlah_gen)
    fitness_populasi = [
        hitung_fitness(individu, barang, kapasitas_tas) for individu in populasi
    ]

    # List berikut dipakai untuk menyimpan riwayat fitness setiap generasi.
    best_fitness_list = []
    worst_fitness_list = []
    avg_fitness_list = []
    all_fitness = []

    # Menyimpan solusi terbaik yang pernah ditemukan selama semua generasi.
    best_individu = None
    best_fitness_overall = 0

    for generasi in range(jumlah_generasi):
        # Hitung ulang fitness karena populasi berubah pada akhir generasi.
        fitness_populasi = [
            hitung_fitness(individu, barang, kapasitas_tas) for individu in populasi
        ]

        # Statistik ini dipakai untuk evaluasi dan visualisasi proses GA.
        best_fitness = max(fitness_populasi)
        worst_fitness = min(fitness_populasi)
        avg_fitness = sum(fitness_populasi) / len(fitness_populasi)

        best_fitness_list.append(best_fitness)
        worst_fitness_list.append(worst_fitness)
        avg_fitness_list.append(avg_fitness)
        all_fitness.append(fitness_populasi.copy())

        if best_fitness > best_fitness_overall:
            best_fitness_overall = best_fitness
            index_best = fitness_populasi.index(best_fitness)
            best_individu = populasi[index_best]

        # new_populasi akan berisi anak-anak untuk menggantikan generasi lama.
        new_populasi = []
        used_indices = []

        while len(new_populasi) < jumlah_populasi:
            # Parent pertama dipilih berdasarkan peluang fitness.
            parent1, idx1 = roulette_wheel_selection(populasi, fitness_populasi)
            used_indices.append(idx1)

            # Parent kedua diambil dari index yang belum dipakai agar parent
            # tidak selalu sama dengan parent pertama.
            available_indices = [
                i for i in range(len(populasi)) if i not in used_indices
            ]
            if not available_indices:
                used_indices = [idx1]
                available_indices = [i for i in range(len(populasi)) if i != idx1]

            parent2, idx2_dalam_available = roulette_wheel_selection([
                populasi[i] for i in available_indices
            ], [fitness_populasi[i] for i in available_indices])
            used_indices.append(available_indices[idx2_dalam_available])

            # Crossover menukar sebagian gen dari dua parent untuk membuat anak.
            if random.random() < prob_crossover:
                anak1, anak2 = one_point_crossover(parent1, parent2)
            else:
                # Jika crossover tidak terjadi, anak adalah salinan parent.
                anak1, anak2 = parent1[:], parent2[:]

            # Mutasi memberi variasi tambahan agar pencarian tidak cepat stagnan.
            if random.random() < prob_mutasi:
                anak1 = swap_mutation(anak1)
            if random.random() < prob_mutasi:
                anak2 = swap_mutation(anak2)

            new_populasi.extend([anak1, anak2])

        populasi = new_populasi[:jumlah_populasi]

    # Visualisasi sebaran fitness semua individu dan tren statistiknya.
    plt.figure(figsize=(12, 7))
    for i in range(jumlah_generasi):
        x = [i + 1] * len(all_fitness[i])
        y = all_fitness[i]
        plt.scatter(x, y, color='gray', alpha=0.1)

    plt.plot(
        range(1, jumlah_generasi + 1),
        best_fitness_list,
        color='blue',
        label='Fitness Tertinggi'
    )
    plt.plot(
        range(1, jumlah_generasi + 1),
        worst_fitness_list,
        color='yellow',
        label='Fitness Terendah'
    )
    plt.plot(
        range(1, jumlah_generasi + 1),
        avg_fitness_list,
        color='red',
        label='Fitness Rata-rata'
    )
    plt.title('Perkembangan Nilai Fitness')
    plt.xlabel('Generasi')
    plt.ylabel('Nilai Fitness')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Ambil nama, nilai, dan bobot barang dari kromosom terbaik.
    selected_items = [
        barang[i][0] for i in range(len(best_individu)) if best_individu[i] == 1
    ]
    selected_value = hitung_fitness(best_individu, barang, kapasitas_tas)
    selected_weight = sum([
        barang[i][2] for i in range(len(best_individu)) if best_individu[i] == 1
    ])

    print(f"Nilai Fitness Terbaik: {selected_value}")
    print(f"Total Bobot: {selected_weight}")
    print("Barang Terpilih:")
    for item in selected_items:
        print(f"- {item}")
        
run_ga(
    jumlah_generasi=50,
    jumlah_populasi=20,
    prob_crossover=0.5,
    prob_mutasi=0.1,
    kapasitas_tas=15
)
