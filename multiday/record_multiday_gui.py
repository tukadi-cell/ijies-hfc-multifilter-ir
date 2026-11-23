# -*- coding: utf-8 -*-
# =====================================================================
# 6. record data R2 (GUI) -- perekaman eksperimen tambahan, revisi IJIES 20267306
# Fungsi sama dengan versi teks:
#   - rentang 25-50 degC; CSV 24x32 nilai 0-255 per frame + CSV suhu mentah
#   - nama file D{hari}_S{sesi}_{konfigurasi}_{kondisi}_R{ulangan}_F{frame}.csv
#   - timestamp per frame, logbook otomatis, urutan kondisi dari jadwal acak
#   - rekaman 60 detik, rekaman lama tidak pernah ditimpa
# Tambahan GUI: pilih port, hari, sesi, folder; tampilan termal langsung;
#   daftar kondisi dengan status; hitung mundur dan pengingat jeda;
#   isian suhu/RH/angin/berat tabung/catatan langsung masuk ke logbook;
#   mode demo (tanpa sensor) untuk latihan.
# Tombol keyboard (klik jendela dulu): r = rekam, u = ulangi, q = keluar
# Tidak perlu paket tambahan: tkinter, numpy, opencv-python, pyserial.
# =====================================================================
import os, csv, time, struct, queue, threading, base64, datetime as dt
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import cv2
import serial
import serial.tools.list_ports

# ---------------------------- PENGATURAN AWAL ------------------------
BASE_DIR = os.path.join('data', 'multiday')
MIN_TEMP, MAX_TEMP = 25.0, 50.0   # rentang pemetaan 8-bit (JANGAN diubah)
DURASI_REKAM = 60                 # detik per kondisi
JEDA_MIN = 120                    # detik, jeda minimal antar-rekaman
SIMPAN_VIDEO = True
TAMPIL_W, TAMPIL_H = 512, 384     # ukuran tampilan di layar (file video tetap 640x480)
# ----------------------------------------------------------------------

JADWAL = {
    1: [('L0', 'CHS'), ('NF', 'HSC'), ('R180', 'SCH'), ('R180', 'CSH'), ('NF', 'HCS'), ('L0', 'SHC')],
    2: [('NF', 'SHC'), ('R180', 'CSH'), ('L0', 'HCS'), ('L0', 'CHS'), ('R180', 'SCH'), ('NF', 'HSC')],
    3: [('R180', 'HCS'), ('L0', 'SCH'), ('NF', 'CHS'), ('NF', 'HSC'), ('L0', 'SHC'), ('R180', 'CSH')],
}
NAMA_KONDISI = {'BG': 'Background awal', 'C': 'Udara bersih', 'H': 'Pelepasan HFC',
                'S': 'Pelepasan gas non-target (LPG/isobutana)', 'BGE': 'Background penutup'}
NAMA_KONFIG = {'L0': 'L0 - filter terpasang, orientasi normal',
               'NF': 'NF - TANPA filter (kontrol)',
               'R180': 'R180 - filter diputar 180 derajat'}
LOG_KOLOM = ['tanggal', 'hari', 'sesi', 'ulangan', 'konfigurasi', 'kondisi', 'urutan_dalam_sesi',
             'jam_mulai', 'jam_selesai', 'jumlah_frame', 'fps_rata2', 'tmin_rata2', 'tmax_rata2',
             'suhu_C', 'RH_persen', 'angin', 'berat_tabung_g', 'catatan', 'folder']


def rencana_sesi(hari, sesi):
    jadwal = JADWAL[(hari - 1) % 3 + 1]
    konfigurasi, urutan = jadwal[sesi - 1]
    return konfigurasi, ['BG'] + list(urutan) + ['BGE']


def ke_8bit(temp):
    t = np.clip(temp[:768], MIN_TEMP, MAX_TEMP)
    norm = np.round((t - MIN_TEMP) * 255.0 / (MAX_TEMP - MIN_TEMP)).astype(np.uint8)
    return norm.reshape(24, 32)


def ke_gambar(norm):
    img = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    return cv2.resize(img, (640, 480), interpolation=cv2.INTER_CUBIC)


def daftar_port():
    return [p.device for p in serial.tools.list_ports.comports()]


def port_otomatis():
    for p in serial.tools.list_ports.comports():
        if any(k in p.description for k in ('USB', 'CP210', 'CH340')):
            return p.device
    return ''


# ---------------------- pembaca kamera (thread) ----------------------
class Pembaca(threading.Thread):
    """Membaca frame dari ESP32 (atau membuat frame demo) di thread terpisah."""

    def __init__(self, port, demo, keluar):
        super().__init__(daemon=True)
        self.port, self.demo, self.q = port, demo, keluar
        self.berhenti = threading.Event()
        self.error = None

    def run(self):
        try:
            if self.demo:
                rng = np.random.default_rng()
                yy, xx = np.mgrid[0:24, 0:32]
                while not self.berhenti.is_set():
                    base = 30 + 3 * np.sin(time.time() / 7) + 0.3 * rng.standard_normal((24, 32))
                    blob = 8 * np.exp(-((yy - 12) ** 2 + (xx - 16) ** 2) / 40)
                    self.q.put((base + blob).astype(np.float32).ravel())
                    time.sleep(0.6)
                return
            ser = serial.Serial(port=self.port, baudrate=115200, timeout=1)
            try:
                while not self.berhenti.is_set():
                    ser.write(b'F')
                    packet = ser.read(768 * 4)
                    if len(packet) == 768 * 4:          # paket tidak lengkap dilewati
                        self.q.put(np.array(struct.unpack('f' * 768, packet), dtype=np.float32))
            finally:
                ser.close()
        except Exception as e:
            self.error = f'{type(e).__name__}: {e}'


# -------------------------- satu rekaman -----------------------------
class Perekam:
    def __init__(self, base_dir, hari, sesi, konfigurasi, kondisi, ulangan, urutan, folder_sesi):
        while os.path.exists(os.path.join(folder_sesi, f'D{hari:02d}_S{sesi:02d}_{konfigurasi}_{kondisi}_R{ulangan}')):
            ulangan += 1                                 # tidak pernah menimpa rekaman lama
        self.base_dir = base_dir
        self.meta = dict(hari=hari, sesi=sesi, konfigurasi=konfigurasi, kondisi=kondisi,
                         ulangan=ulangan, urutan=urutan)
        self.prefix = f'D{hari:02d}_S{sesi:02d}_{konfigurasi}_{kondisi}_R{ulangan}'
        self.dir_8bit = os.path.join(folder_sesi, self.prefix)
        self.dir_raw = os.path.join(folder_sesi, 'raw_temp', self.prefix)
        os.makedirs(self.dir_8bit)
        os.makedirs(self.dir_raw)
        self.ts_file = open(os.path.join(folder_sesi, f'{self.prefix}_timestamps.csv'), 'w', newline='')
        self.ts = csv.writer(self.ts_file)
        self.ts.writerow(['frame', 'waktu_iso', 'detik_sejak_mulai', 'tmin_C', 'tmax_C'])
        self.video = None
        if SIMPAN_VIDEO:
            self.video = cv2.VideoWriter(os.path.join(folder_sesi, f'{self.prefix}.avi'),
                                         cv2.VideoWriter_fourcc(*'XVID'), 10, (640, 480))
        self.t0 = time.time()
        self.mulai = dt.datetime.now()
        self.n = 0
        self.tmin, self.tmax = [], []

    def simpan(self, temp, norm, img):
        self.n += 1
        name = f'{self.prefix}_F{self.n:04d}.csv'
        np.savetxt(os.path.join(self.dir_8bit, name), norm, delimiter=',', fmt='%d')
        np.savetxt(os.path.join(self.dir_raw, name), temp[:768].reshape(24, 32), delimiter=',', fmt='%.2f')
        self.ts.writerow([self.n, dt.datetime.now().isoformat(timespec='milliseconds'),
                          f'{time.time() - self.t0:.3f}', f'{temp.min():.2f}', f'{temp.max():.2f}'])
        self.tmin.append(float(temp.min())); self.tmax.append(float(temp.max()))
        if self.video is not None:
            self.video.write(img)

    def tutup(self, logbook, lingkungan):
        self.ts_file.close()
        if self.video is not None:
            self.video.release()
        akhir = dt.datetime.now()
        dur = max((akhir - self.mulai).total_seconds(), 1e-6)
        baris = dict(tanggal=self.mulai.date().isoformat(), hari=f"D{self.meta['hari']:02d}",
                     sesi=f"S{self.meta['sesi']:02d}", ulangan=f"R{self.meta['ulangan']}",
                     konfigurasi=self.meta['konfigurasi'], kondisi=self.meta['kondisi'],
                     urutan_dalam_sesi=self.meta['urutan'],
                     jam_mulai=self.mulai.strftime('%H:%M:%S'), jam_selesai=akhir.strftime('%H:%M:%S'),
                     jumlah_frame=self.n, fps_rata2=f'{self.n / dur:.2f}',
                     tmin_rata2=f'{np.mean(self.tmin):.2f}' if self.tmin else '',
                     tmax_rata2=f'{np.mean(self.tmax):.2f}' if self.tmax else '',
                     folder=os.path.relpath(self.dir_8bit, self.base_dir), **lingkungan)
        baru = not os.path.exists(logbook)
        with open(logbook, 'a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=LOG_KOLOM)
            if baru:
                w.writeheader()
            w.writerow(baris)
        return self.n, self.n / dur


# ------------------------------- GUI ---------------------------------
class Aplikasi:
    def __init__(self, root):
        self.root = root
        root.title('Perekaman MLX90640 - Eksperimen R2')
        self.q = queue.Queue()
        self.pembaca = None
        self.rec = None
        self.rencana = None            # (konfigurasi, urutan, folder_sesi, logbook)
        self.langkah = 0
        self.terakhir = None
        self.akhir_rekam = None
        self.t_prev = time.time()
        self.fps = 0.0
        self.n_frame = 0

        # --- kiri: tampilan termal
        kiri = ttk.Frame(root, padding=6); kiri.grid(row=0, column=0, sticky='n')
        # gambar kosong sebagai awal: ukuran Label menjadi piksel (bukan karakter)
        self.foto = tk.PhotoImage(width=TAMPIL_W, height=TAMPIL_H)
        self.layar = tk.Label(kiri, bg='black', image=self.foto, bd=0); self.layar.pack()
        self.info = ttk.Label(kiri, text='Kamera belum terhubung', font=('Consolas', 11)); self.info.pack(anchor='w')
        self.status = tk.Label(kiri, text='', font=('Segoe UI', 16, 'bold'), anchor='w', justify='left')
        self.status.pack(fill='x', pady=(4, 0))
        self.logbox = tk.Text(kiri, height=7, width=70, font=('Consolas', 9)); self.logbox.pack(fill='x', pady=4)

        # --- kanan: panel kontrol
        kanan = ttk.Frame(root, padding=6); kanan.grid(row=0, column=1, sticky='n')

        f1 = ttk.LabelFrame(kanan, text='1. Kamera', padding=6); f1.pack(fill='x')
        self.v_port = tk.StringVar(value=port_otomatis())
        self.cb_port = ttk.Combobox(f1, textvariable=self.v_port, values=daftar_port(), width=12)
        self.cb_port.grid(row=0, column=0, padx=2)
        ttk.Button(f1, text='Refresh', command=self.refresh_port).grid(row=0, column=1, padx=2)
        self.v_demo = tk.BooleanVar(value=False)
        ttk.Checkbutton(f1, text='Mode demo (tanpa sensor)', variable=self.v_demo).grid(row=1, column=0, columnspan=2, sticky='w')
        self.b_hub = ttk.Button(f1, text='Hubungkan kamera', command=self.hubungkan)
        self.b_hub.grid(row=2, column=0, columnspan=2, sticky='ew', pady=2)

        f2 = ttk.LabelFrame(kanan, text='2. Sesi', padding=6); f2.pack(fill='x', pady=4)
        ttk.Label(f2, text='Hari').grid(row=0, column=0, sticky='w')
        self.v_hari = tk.IntVar(value=1)
        ttk.Spinbox(f2, from_=1, to=9, textvariable=self.v_hari, width=5).grid(row=0, column=1, sticky='w')
        ttk.Label(f2, text='Sesi').grid(row=0, column=2, sticky='w', padx=(8, 0))
        self.v_sesi = tk.IntVar(value=1)
        ttk.Spinbox(f2, from_=1, to=6, textvariable=self.v_sesi, width=5).grid(row=0, column=3, sticky='w')
        self.v_dir = tk.StringVar(value=BASE_DIR)
        ttk.Entry(f2, textvariable=self.v_dir, width=30).grid(row=1, column=0, columnspan=3, sticky='ew', pady=2)
        ttk.Button(f2, text='...', width=3, command=self.pilih_folder).grid(row=1, column=3, sticky='w')
        self.b_sesi = ttk.Button(f2, text='Terapkan sesi', command=self.terapkan_sesi)
        self.b_sesi.grid(row=2, column=0, columnspan=4, sticky='ew', pady=2)
        self.l_konfig = tk.Label(f2, text='', font=('Segoe UI', 11, 'bold'), fg='#0b5394', wraplength=280, justify='left')
        self.l_konfig.grid(row=3, column=0, columnspan=4, sticky='w')
        self.f_urutan = ttk.Frame(f2); self.f_urutan.grid(row=4, column=0, columnspan=4, sticky='w')
        self.l_urutan = []

        f3 = ttk.LabelFrame(kanan, text='3. Kondisi lingkungan (masuk ke logbook)', padding=6); f3.pack(fill='x')
        self.v_env = {}
        for i, (key, label, w) in enumerate([('suhu_C', 'Suhu (C)', 8), ('RH_persen', 'RH (%)', 8),
                                             ('berat_tabung_g', 'Berat tabung (g)', 8)]):
            ttk.Label(f3, text=label).grid(row=i, column=0, sticky='w')
            self.v_env[key] = tk.StringVar()
            ttk.Entry(f3, textvariable=self.v_env[key], width=w).grid(row=i, column=1, sticky='w')
        ttk.Label(f3, text='Angin').grid(row=3, column=0, sticky='w')
        self.v_env['angin'] = tk.StringVar(value='tenang')
        ttk.Combobox(f3, textvariable=self.v_env['angin'], values=['tenang', 'lemah', 'sedang', 'kuat'],
                     width=10).grid(row=3, column=1, sticky='w')
        ttk.Label(f3, text='Catatan').grid(row=4, column=0, sticky='w')
        self.v_env['catatan'] = tk.StringVar()
        ttk.Entry(f3, textvariable=self.v_env['catatan'], width=30).grid(row=4, column=1, sticky='w')

        f4 = ttk.LabelFrame(kanan, text='4. Rekam', padding=6); f4.pack(fill='x', pady=4)
        self.b_rekam = tk.Button(f4, text='REKAM kondisi berikutnya  [r]', bg='#c62828', fg='white',
                                 font=('Segoe UI', 11, 'bold'), command=self.rekam_berikut)
        self.b_rekam.pack(fill='x', pady=2)
        self.b_ulang = ttk.Button(f4, text='Ulangi kondisi terakhir  [u]', command=self.ulangi)
        self.b_ulang.pack(fill='x', pady=2)
        self.b_stop = ttk.Button(f4, text='Hentikan rekaman sekarang', command=self.hentikan)
        self.b_stop.pack(fill='x', pady=2)
        ttk.Button(f4, text='Keluar  [q]', command=self.keluar).pack(fill='x', pady=(8, 2))

        root.bind('<KeyPress-r>', lambda e: self.tombol(e, self.rekam_berikut))
        root.bind('<KeyPress-u>', lambda e: self.tombol(e, self.ulangi))
        root.bind('<KeyPress-q>', lambda e: self.tombol(e, self.keluar))
        root.protocol('WM_DELETE_WINDOW', self.keluar)
        self.perbarui_tombol()
        self.root.after(50, self.loop)

    # ---------- utilitas
    def tombol(self, e, aksi):
        # huruf r/u/q yang diketik di kotak isian (mis. Catatan) tidak memicu aksi
        if isinstance(e.widget, (tk.Entry, ttk.Entry, ttk.Combobox, ttk.Spinbox, tk.Text)):
            return
        aksi()

    def tulis(self, s):
        self.logbox.insert('end', f'{dt.datetime.now():%H:%M:%S}  {s}\n'); self.logbox.see('end')

    def refresh_port(self):
        self.cb_port['values'] = daftar_port()
        if not self.v_port.get():
            self.v_port.set(port_otomatis())

    def pilih_folder(self):
        d = filedialog.askdirectory(initialdir=self.v_dir.get() if os.path.isdir(self.v_dir.get()) else None)
        if d:
            self.v_dir.set(os.path.normpath(d))

    def perbarui_tombol(self):
        ada_kamera = self.pembaca is not None and self.pembaca.is_alive()
        sisa = self.rencana is not None and self.langkah < len(self.rencana[1])
        st = lambda ok: 'normal' if ok else 'disabled'
        self.b_rekam.config(state=st(ada_kamera and self.rec is None and sisa))
        self.b_ulang.config(state=st(ada_kamera and self.rec is None and self.terakhir is not None))
        self.b_stop.config(state=st(self.rec is not None))
        self.b_sesi.config(state=st(self.rec is None))
        self.b_hub.config(state=st(self.rec is None))

    def gambar_urutan(self):
        for w in self.l_urutan:
            w.destroy()
        self.l_urutan = []
        if self.rencana is None:
            return
        for i, k in enumerate(self.rencana[1]):
            if self.rec is not None and self.terakhir and self.terakhir[1] == i + 1:
                tanda, warna = 'REKAM', '#c62828'
            elif i < self.langkah:
                tanda, warna = 'selesai', '#2e7d32'
            elif i == self.langkah:
                tanda, warna = 'berikut', '#e65100'
            else:
                tanda, warna = '', '#555555'
            lb = tk.Label(self.f_urutan, text=f'{i + 1}. {k:<3} {NAMA_KONDISI[k]}   {tanda}', fg=warna,
                          font=('Consolas', 10, 'bold' if tanda else 'normal'))
            lb.pack(anchor='w')
            self.l_urutan.append(lb)

    # ---------- aksi
    def hubungkan(self):
        if self.pembaca is not None:
            self.pembaca.berhenti.set(); self.pembaca.join(timeout=2)
        demo = self.v_demo.get()
        port = self.v_port.get().strip()
        if not demo and not port:
            messagebox.showwarning('Port', 'Pilih port kamera (mis. COM4) atau aktifkan mode demo.')
            return
        self.n_frame = 0
        self.pembaca = Pembaca(port, demo, self.q)
        self.pembaca.start()
        self.tulis('Mode DEMO aktif (data tiruan, jangan dipakai untuk analisis).' if demo
                   else f'Menghubungkan ke {port} ...')
        self.root.after(1500, self.cek_pembaca)
        self.root.after(6000, self.cek_frame)

    def cek_pembaca(self):
        if self.pembaca is not None and self.pembaca.error:
            self.tulis(f'GAGAL membuka kamera: {self.pembaca.error}')
            messagebox.showerror('Kamera', self.pembaca.error)
        self.perbarui_tombol()

    def cek_frame(self):
        if self.pembaca is not None and self.pembaca.is_alive() and self.n_frame == 0:
            self.tulis('Belum ada frame dari kamera setelah 6 detik. Periksa: port benar? Serial Monitor Arduino '
                       'sudah ditutup? Sketch ESP32 mengirim 768 float saat menerima huruf F?')
            self.info.config(text='Terhubung, tetapi belum ada frame dari kamera')

    def terapkan_sesi(self):
        try:
            hari, sesi = int(self.v_hari.get()), int(self.v_sesi.get())
            assert hari >= 1 and 1 <= sesi <= 6
        except Exception:
            messagebox.showwarning('Sesi', 'Hari harus >= 1 dan sesi 1-6.'); return
        konfigurasi, urutan = rencana_sesi(hari, sesi)
        base = self.v_dir.get()
        folder_hari = os.path.join(base, f'D{hari:02d}_{dt.date.today().isoformat()}')
        folder_sesi = os.path.join(folder_hari, f'S{sesi:02d}_{konfigurasi}')
        os.makedirs(folder_sesi, exist_ok=True)
        self.rencana = (konfigurasi, urutan, folder_sesi, os.path.join(folder_hari, f'logbook_D{hari:02d}.csv'))
        self.hari, self.sesi, self.base = hari, sesi, base
        self.langkah, self.terakhir, self.akhir_rekam = 0, None, None
        self.l_konfig.config(text=f'Konfigurasi: {NAMA_KONFIG[konfigurasi]}')
        self.gambar_urutan()
        self.tulis(f'Sesi D{hari:02d} S{sesi:02d} -> {konfigurasi}. Folder: {folder_sesi}')
        self.perbarui_tombol()
        messagebox.showinfo('Konfigurasi optik', f'Pasang konfigurasi:\n\n{NAMA_KONFIG[konfigurasi]}\n\n'
                                                 'lalu tekan REKAM untuk background awal.')

    def _mulai(self, kondisi, urutan_ke):
        konfigurasi, _, folder_sesi, _ = self.rencana
        if self.akhir_rekam is not None and time.time() - self.akhir_rekam < JEDA_MIN:
            if not messagebox.askyesno('Jeda', f'Jeda baru {time.time() - self.akhir_rekam:.0f} detik '
                                               f'(minimal {JEDA_MIN}). Tetap rekam?'):
                return False
        self.rec = Perekam(self.base, self.hari, self.sesi, konfigurasi, kondisi, 1, urutan_ke, folder_sesi)
        self.tulis(f'Mulai rekam: {self.rec.prefix}')
        return True

    def rekam_berikut(self):
        if str(self.b_rekam['state']) == 'disabled':
            return
        k = self.rencana[1][self.langkah]
        if self._mulai(k, self.langkah + 1):
            self.terakhir = (k, self.langkah + 1)
            self.langkah += 1
            self.gambar_urutan(); self.perbarui_tombol()

    def ulangi(self):
        if str(self.b_ulang['state']) == 'disabled':
            return
        if self._mulai(*self.terakhir):
            self.gambar_urutan(); self.perbarui_tombol()

    def tutup_rekaman(self, dihentikan=False):
        env = {k: v.get().strip() for k, v in self.v_env.items()}
        if dihentikan:
            env['catatan'] = (env['catatan'] + '; ' if env['catatan'] else '') + f'dihentikan manual sebelum {DURASI_REKAM} s'
        n, fps = self.rec.tutup(self.rencana[3], env)
        self.tulis(f'Selesai: {self.rec.prefix} | {n} frame | {fps:.2f} fps' + (' (DIHENTIKAN)' if dihentikan else ''))
        self.rec, self.akhir_rekam = None, time.time()
        self.v_env['catatan'].set('')
        if self.langkah >= len(self.rencana[1]):
            self.tulis('Semua kondisi sesi ini selesai. Ganti nomor sesi lalu tekan "Terapkan sesi".')
        self.gambar_urutan(); self.perbarui_tombol()

    def hentikan(self):
        if self.rec is not None:
            self.tutup_rekaman(dihentikan=True)

    def keluar(self):
        if self.rec is not None:
            if not messagebox.askyesno('Keluar', 'Rekaman sedang berjalan. Hentikan dan keluar?'):
                return
            self.tutup_rekaman(dihentikan=True)
        if self.pembaca is not None:
            self.pembaca.berhenti.set()
        self.root.destroy()

    # ---------- loop tampilan
    def loop(self):
        terbaru = None
        while True:
            try:
                temp = self.q.get_nowait()
            except queue.Empty:
                break
            self.n_frame += 1
            norm = ke_8bit(temp)
            img = ke_gambar(norm)
            now = time.time()
            self.fps = 1.0 / max(now - self.t_prev, 1e-6); self.t_prev = now
            if self.rec is not None:
                self.rec.simpan(temp, norm, img)        # setiap frame yang diterima disimpan
            terbaru = (temp, img)
        if terbaru is not None:
            temp, img = terbaru
            tampil = cv2.resize(img, (TAMPIL_W, TAMPIL_H), interpolation=cv2.INTER_AREA)
            ok, png = cv2.imencode('.png', tampil)
            self.foto = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
            self.layar.config(image=self.foto)
            self.info.config(text=f'Tmin {temp.min():5.1f} C   Tmax {temp.max():5.1f} C   FPS {self.fps:4.2f}'
                                  + ('   [DEMO]' if self.pembaca and self.pembaca.demo else ''))
        if self.pembaca is not None and self.pembaca.error and not self.pembaca.is_alive():
            self.info.config(text=f'Kamera terputus: {self.pembaca.error}')

        # status besar
        if self.rec is not None:
            sisa = DURASI_REKAM - (time.time() - self.rec.t0)
            self.status.config(text=f'MEREKAM {self.rec.meta["kondisi"]} - sisa {max(sisa, 0):4.0f} s  '
                                    f'({self.rec.n} frame)', fg='#c62828')
            if sisa <= 0:
                self.tutup_rekaman()
        elif self.rencana is None:
            self.status.config(text='Hubungkan kamera, lalu terapkan sesi.', fg='#555555')
        elif self.langkah < len(self.rencana[1]):
            k = self.rencana[1][self.langkah]
            if self.akhir_rekam is None:
                self.status.config(text=f'Siap: {k} - {NAMA_KONDISI[k]}', fg='#e65100')
            else:
                j = time.time() - self.akhir_rekam
                cukup = j >= JEDA_MIN
                self.status.config(text=f'Berikut: {k} - {NAMA_KONDISI[k]}\nJeda {int(j) // 60}:{int(j) % 60:02d}'
                                        + ('  (cukup)' if cukup else f'  (tunggu min. {JEDA_MIN // 60} menit)'),
                                   fg='#2e7d32' if cukup else '#e65100')
        else:
            self.status.config(text='Sesi selesai.', fg='#2e7d32')
        self.root.after(50, self.loop)


try:                                   # tampilan tajam di Windows dengan skala layar 125-150%
    import ctypes
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass
root = tk.Tk()
app = Aplikasi(root)
root.mainloop()
