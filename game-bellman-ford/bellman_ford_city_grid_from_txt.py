import tkinter as tk
from tkinter import ttk, messagebox
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

INF = 10**15
CITIES = ["SUKABUMI", "CIANJUR", "BANDUNG", "BOGOR", "JAKARTA"]

@dataclass(frozen=True)
class Edge:
    u: str
    v: str
    w: int

def norm_city(s: str) -> str:
    return s.strip().upper()

def parse_edges_txt(filename: str) -> List[Edge]:
    edges: List[Edge] = []
    cityset = set(CITIES)

    with open(filename, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = [p.strip() for p in s.split(",")]
            if len(parts) != 3:
                raise ValueError(f"Baris {line_no}: format harus DARI,KE,BOBOT")
            u = norm_city(parts[0])
            v = norm_city(parts[1])
            if u not in cityset or v not in cityset:
                raise ValueError(f"Baris {line_no}: kota harus salah satu dari {', '.join(CITIES)}")
            if u == v:
                raise ValueError(f"Baris {line_no}: DARI dan KE tidak boleh sama")
            try:
                w = int(parts[2])
            except ValueError:
                raise ValueError(f"Baris {line_no}: BOBOT harus bilangan bulat")
            edges.append(Edge(u, v, w))

    if not edges:
        raise ValueError("Edge kosong.")
    return edges

class CityGridBellmanFord(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Mini Game Bellman–Ford (Kota -> Grid 5x5, Step Mode)")
        self.geometry("980x640")
        self.resizable(False, False)

        # Visual 5x5
        self.rows = 5
        self.cols = 5

        # Posisi kota di grid 5x5 (biar terasa mirip map)
        # Kamu bisa ubah kalau mau layout lain
        self.city_pos: Dict[str, Tuple[int, int]] = {
            "SUKABUMI": (0, 0),  # P default
            "CIANJUR":  (0, 2),
            "BANDUNG":  (2, 2),
            "BOGOR":    (2, 4),
            "JAKARTA":  (4, 4),  # G default
        }

        # Sel X dekoratif supaya mirip gambar
        self.walls: Set[Tuple[int, int]] = {
            (0, 4),
            (1, 1),
            (1, 3),
            (3, 2),
            (3, 3),
        }
        # Pastikan sel kota tidak jadi X
        for c in CITIES:
            self.walls.discard(self.city_pos[c])

        # Graph data
        self.edges: List[Edge] = []
        self.adj: Dict[str, List[str]] = {c: [] for c in CITIES}

        # Bellman-Ford state
        self.source: str = "SUKABUMI"
        self.goal: str = "JAKARTA"
        self.dist: Dict[str, int] = {}
        self.pred: Dict[str, Optional[str]] = {}
        self.neg_affected: Set[str] = set()

        self.iteration = 0
        self.edge_index = 0
        self.active = False
        self.updated_in_iter = False

        # Path highlight
        self.path_cities: Set[str] = set()

        self._build_ui()
        self._render_grid()
        self._log("Isi nama file level, klik Load TXT. Lalu Init. Step atau Run. Lalu Tampilkan Path.")

    def _build_ui(self):
        left = tk.Frame(self)
        left.place(x=16, y=16, width=610, height=608)

        right = tk.Frame(self)
        right.place(x=640, y=16, width=324, height=608)

        tk.Label(left, text="Game Map Sederhana - Bellman–Ford", font=("Segoe UI", 14, "bold")).pack(anchor="w")

        self.grid_frame = tk.Frame(left)
        self.grid_frame.pack(anchor="w", pady=12)

        self.cell_lbl: Dict[Tuple[int, int], tk.Label] = {}
        for r in range(self.rows):
            for c in range(self.cols):
                lbl = tk.Label(
                    self.grid_frame,
                    width=8,
                    height=4,
                    font=("Consolas", 12, "bold"),
                    relief="solid",
                    bd=1
                )
                lbl.grid(row=r, column=c, padx=4, pady=4)
                self.cell_lbl[(r, c)] = lbl

        self.info_line = tk.StringVar(value="Load TXT dulu.")
        tk.Label(left, textvariable=self.info_line, font=("Segoe UI", 10), wraplength=600, justify="left").pack(anchor="w", pady=(8, 0))

        tk.Label(right, text="Input", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(right, text="Nama file TXT kota (DARI,KE,BOBOT)", justify="left", wraplength=320).pack(anchor="w", pady=(6, 2))

        self.file_entry = tk.Entry(right)
        self.file_entry.pack(fill="x", pady=2)
        self.file_entry.insert(0, "level1.txt")

        tk.Button(right, text="Load TXT", command=self.load_txt).pack(fill="x", pady=6)

        tk.Label(right, text="Sumber dan Tujuan", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 0))

        tk.Label(right, text="P (source)", anchor="w").pack(fill="x")
        self.source_box = ttk.Combobox(right, values=CITIES, state="readonly")
        self.source_box.pack(fill="x", pady=4)
        self.source_box.set(self.source)

        tk.Label(right, text="G (goal)", anchor="w").pack(fill="x")
        self.goal_box = ttk.Combobox(right, values=CITIES, state="readonly")
        self.goal_box.pack(fill="x", pady=4)
        self.goal_box.set(self.goal)

        tk.Label(right, text="Kontrol Bellman–Ford", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 0))
        tk.Button(right, text="Init", command=self.init_bf).pack(fill="x", pady=4)
        tk.Button(right, text="Step: 1 Relax Edge", command=self.step_edge).pack(fill="x", pady=4)
        tk.Button(right, text="Step: 1 Iterasi", command=self.step_iteration).pack(fill="x", pady=4)
        tk.Button(right, text="Run Sampai Selesai", command=self.run_all).pack(fill="x", pady=4)

        tk.Button(right, text="Tampilkan Path P ke G", command=self.show_path).pack(fill="x", pady=10)
        tk.Button(right, text="Reset Hasil", command=self.reset_result).pack(fill="x", pady=4)

        tk.Label(right, text="Log", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(10, 0))
        self.log_box = tk.Text(right, height=16, bg="#ffffff", fg="#111827")
        self.log_box.pack(fill="both", expand=True, pady=6)

    def _log(self, msg: str):
        self.log_box.insert("end", msg + "\n")
        self.log_box.see("end")

    def _set_info(self, msg: str):
        self.info_line.set(msg)

    def load_txt(self):
        fname = self.file_entry.get().strip()
        if not fname:
            messagebox.showerror("Error", "Nama file kosong.")
            return
        try:
            self.edges = parse_edges_txt(fname)
        except Exception as e:
            messagebox.showerror("Error Load TXT", str(e))
            return

        self.adj = {c: [] for c in CITIES}
        for e in self.edges:
            self.adj[e.u].append(e.v)

        self.reset_result(silent=True)
        self._log(f"Load TXT sukses: {fname}. Edge={len(self.edges)}")
        self._set_info("Load sukses. Pilih P dan G. Lalu klik Init.")
        self._render_grid()

    def reset_result(self, silent=False):
        self.dist = {}
        self.pred = {}
        self.neg_affected = set()
        self.path_cities = set()

        self.iteration = 0
        self.edge_index = 0
        self.active = False
        self.updated_in_iter = False

        if not silent:
            self._log("Hasil direset.")
            self._set_info("Reset. Load TXT. Init. Step atau Run. Lalu Tampilkan Path.")
        self._render_grid()

    def init_bf(self):
        if not self.edges:
            messagebox.showinfo("Info", "Load TXT dulu.")
            return

        self.source = self.source_box.get().strip().upper()
        self.goal = self.goal_box.get().strip().upper()
        if self.source not in CITIES or self.goal not in CITIES:
            messagebox.showerror("Error", "P atau G tidak valid.")
            return

        self.dist = {c: INF for c in CITIES}
        self.pred = {c: None for c in CITIES}
        self.dist[self.source] = 0

        self.neg_affected = set()
        self.path_cities = set()

        self.iteration = 0
        self.edge_index = 0
        self.active = True
        self.updated_in_iter = False

        self._log(f"Init. P={self.source}, G={self.goal}. Mulai iterasi V-1={len(CITIES)-1}.")
        self._set_info("Init selesai. Pakai Step atau Run. Setelah selesai, klik Tampilkan Path.")
        self._render_grid()

    def _relax(self, e: Edge) -> bool:
        if self.dist.get(e.u, INF) >= INF:
            return False
        nd = self.dist[e.u] + e.w
        if nd < self.dist.get(e.v, INF):
            self.dist[e.v] = nd
            self.pred[e.v] = e.u
            return True
        return False

    def _finish_detect_neg_cycle(self):
        affected: Set[str] = set()
        for e in self.edges:
            if self.dist.get(e.u, INF) >= INF:
                continue
            if self.dist[e.u] + e.w < self.dist.get(e.v, INF):
                affected.add(e.u)
                affected.add(e.v)

        if not affected:
            self.neg_affected = set()
            self._log("Selesai. Tidak ada negative cycle yang bisa dicapai dari P.")
            return

        q = list(affected)
        seen = set(affected)
        while q:
            cur = q.pop(0)
            for nxt in self.adj.get(cur, []):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)

        self.neg_affected = seen
        self._log("Selesai. Negative cycle terdeteksi. Node terdampak: " + ", ".join(sorted(seen)))

    def step_edge(self):
        if not self.active or not self.dist:
            messagebox.showinfo("Info", "Klik Init dulu.")
            return

        if self.iteration >= len(CITIES) - 1:
            self.active = False
            self._finish_detect_neg_cycle()
            self._set_info("Proses selesai. Klik Tampilkan Path.")
            return

        e = self.edges[self.edge_index]
        changed = self._relax(e)
        if changed:
            self.updated_in_iter = True

        self._log(
            f"Iter {self.iteration+1}/{len(CITIES)-1} | Edge {self.edge_index+1}/{len(self.edges)} "
            f"{e.u}->{e.v} w={e.w} " + ("UPDATE" if changed else "skip")
        )

        self.edge_index += 1
        if self.edge_index >= len(self.edges):
            self._log(f"Selesai iterasi {self.iteration+1}. Ada update: {self.updated_in_iter}.")
            self.iteration += 1
            self.edge_index = 0
            self.updated_in_iter = False

        self._render_grid()

    def step_iteration(self):
        if not self.active or not self.dist:
            messagebox.showinfo("Info", "Klik Init dulu.")
            return

        if self.iteration >= len(CITIES) - 1:
            self.active = False
            self._finish_detect_neg_cycle()
            self._set_info("Proses selesai. Klik Tampilkan Path.")
            return

        any_change = False
        for e in self.edges:
            if self._relax(e):
                any_change = True

        self.iteration += 1
        self.edge_index = 0
        self._log(f"Step 1 iterasi: sekarang {self.iteration}/{len(CITIES)-1}. Ada update: {any_change}.")

        if not any_change:
            self.active = False
            self._finish_detect_neg_cycle()
            self._set_info("Konvergen cepat. Klik Tampilkan Path.")

        self._render_grid()

    def run_all(self):
        if not self.active or not self.dist:
            messagebox.showinfo("Info", "Klik Init dulu.")
            return

        for it in range(self.iteration, len(CITIES) - 1):
            any_change = False
            for e in self.edges:
                if self._relax(e):
                    any_change = True
            self.iteration = it + 1
            self.edge_index = 0
            self._log(f"Run iter {self.iteration}/{len(CITIES)-1}. Ada update: {any_change}.")
            if not any_change:
                break

        self.active = False
        self._finish_detect_neg_cycle()
        self._set_info("Run selesai. Klik Tampilkan Path.")
        self._render_grid()

    def show_path(self):
        if not self.dist:
            messagebox.showinfo("Info", "Klik Init lalu jalankan Step atau Run dulu.")
            return

        if self.goal in self.neg_affected:
            self.path_cities = set()
            self._render_grid()
            self._set_info("G terdampak negative cycle. Jarak terpendek tidak terdefinisi. Status: NEG.")
            return

        d = self.dist.get(self.goal, INF)
        if d >= INF // 2:
            self.path_cities = set()
            self._render_grid()
            self._set_info("G tidak terjangkau dari P. Status: INF.")
            return

        path = []
        cur = self.goal
        seen = set()
        while cur is not None:
            if cur in seen:
                break
            seen.add(cur)
            path.append(cur)
            if cur == self.source:
                break
            cur = self.pred.get(cur)

        if not path or path[-1] != self.source:
            self.path_cities = set()
            self._render_grid()
            self._set_info("Rute tidak bisa direkonstruksi.")
            return

        path.reverse()
        self.path_cities = set(path)

        langkah = max(0, len(path) - 1)
        self._set_info(f"Jarak Terpendek: biaya={d}. Langkah={langkah}. Path disorot kuning.")
        self._render_grid()

    def _render_grid(self):
        # Balik: coord->city
        pos_city: Dict[Tuple[int, int], str] = {self.city_pos[c]: c for c in CITIES}

        for r in range(self.rows):
            for c in range(self.cols):
                cell = (r, c)
                lbl = self.cell_lbl[cell]

                # X
                if cell in self.walls:
                    lbl.config(text="X", bg="#1f2937", fg="#e5e7eb")
                    continue

                city = pos_city.get(cell)
                is_city = city is not None

                bg = "#ffffff"
                fg = "#111827"
                txt = ""

                if is_city:
                    # Label kota singkat biar rapi
                    short = {
                        "SUKABUMI": "S",
                        "CIANJUR": "C",
                        "BANDUNG": "B",
                        "BOGOR": "O",
                        "JAKARTA": "J",
                    }[city]

                    # P dan G ditulis seperti gambar
                    if self.dist:
                        # Setelah jalan, kamu bisa tampilkan kota tetap, dan P/G
                        if city == self.source:
                            txt = "P"
                        elif city == self.goal:
                            txt = "G"
                        else:
                            txt = short
                    else:
                        # Sebelum init, tetap kasih penanda P/G
                        if city == self.source:
                            txt = "P"
                        elif city == self.goal:
                            txt = "G"
                        else:
                            txt = short

                    # Kuning hanya untuk path (termasuk P dan G)
                    if city in self.path_cities:
                        bg = "#f4c430"

                    # Kalau NEG, tampilkan tulisan NEG kecil tapi tetap putih
                    if self.dist and (city in self.neg_affected):
                        # jangan ganggu aturan warna, tetap putih
                        if city != self.source and city != self.goal:
                            txt = "NEG"

                lbl.config(text=txt, bg=bg, fg=fg)

def main():
    app = CityGridBellmanFord()
    app.mainloop()

if __name__ == "__main__":
    main()
