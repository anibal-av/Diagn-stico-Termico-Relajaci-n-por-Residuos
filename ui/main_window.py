import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

from core.validator import validar_sistema
from core.solver import resolver_relajacion_residuos
from ui.convergence_plot import ConvergencePlot


class MainWindow(tk.Tk):
    """Ventana principal de la aplicación de Relajación por Residuos."""

    def __init__(self):
        super().__init__()
        self.title("Métodos Numéricos — Relajación por Residuos")
        self.geometry("1260x760")
        self.minsize(1100, 680)
        self.configure(bg="#F4F6F9")

        self._configurar_estilos()

        self.n_var = tk.IntVar(value=4)
        self.tol_var = tk.StringVar(value="1e-5")
        self.max_iter_var = tk.StringVar(value="200")
        self.modo_termico = True

        self.entries_A: list[list[ttk.Entry]] = []
        self.entries_b: list[ttk.Entry] = []

        self._construir_interfaz()
        self.cargar_problema_termico()

    def _configurar_estilos(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure("TFrame", background="#F4F6F9")
        style.configure("Card.TFrame", background="#FFFFFF", relief="solid", borderwidth=1)
        style.configure("Title.TLabel", background="#F4F6F9", foreground="#0F172A", font=("Helvetica", 15, "bold"))
        style.configure("Subtitle.TLabel", background="#F4F6F9", foreground="#475569", font=("Helvetica", 10))
        style.configure("CardHeader.TLabel", background="#FFFFFF", foreground="#1B365D", font=("Helvetica", 11, "bold"))
        style.configure("Body.TLabel", background="#FFFFFF", foreground="#1E293B", font=("Helvetica", 10))

        style.configure(
            "Primary.TButton",
            background="#1B365D",
            foreground="#FFFFFF",
            font=("Helvetica", 10, "bold"),
            padding=(12, 7),
        )
        style.map("Primary.TButton", background=[("active", "#274C77")])

        style.configure(
            "Secondary.TButton",
            background="#E2E8F0",
            foreground="#0F172A",
            font=("Helvetica", 9, "bold"),
            padding=(10, 6),
        )
        style.map("Secondary.TButton", background=[("active", "#CBD5E1")])

        style.configure("Treeview", font=("Menlo", 10), rowheight=24)
        style.configure("Treeview.Heading", font=("Helvetica", 10, "bold"), background="#E2E8F0", foreground="#0F172A")

    def _construir_interfaz(self) -> None:
        # Encabezado superior
        header = ttk.Frame(self, padding=(16, 12, 16, 6))
        header.pack(fill=tk.X)

        ttk.Label(header, text="Método de Relajación por Residuos", style="Title.TLabel").pack(side=tk.LEFT)
        ttk.Label(
            header,
            text="Resolución iterativa de sistemas lineales Ax = b",
            style="Subtitle.TLabel",
        ).pack(side=tk.RIGHT, pady=(4, 0))

        # Contenedor principal dividido en 2 columnas
        body = ttk.Frame(self, padding=(16, 6, 16, 16))
        body.pack(fill=tk.BOTH, expand=True)

        # --- PANEL IZQUIERDO: Entrada de datos ---
        left_card = ttk.Frame(body, style="Card.TFrame", padding=14)
        left_card.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))

        ttk.Label(left_card, text="1. Configuración del Sistema (Ax = b)", style="CardHeader.TLabel").pack(anchor="w")

        # Barra de dimensión y precarga
        ctrl_bar = ttk.Frame(left_card, style="Card.TFrame", padding=(0, 10))
        ctrl_bar.pack(fill=tk.X)

        ttk.Label(ctrl_bar, text="Dimensión (n):", style="Body.TLabel").pack(side=tk.LEFT)
        spin_n = ttk.Spinbox(
            ctrl_bar,
            from_=2,
            to=6,
            width=4,
            textvariable=self.n_var,
            command=self._cambiar_dimension_manual,
            font=("Helvetica", 10),
        )
        spin_n.pack(side=tk.LEFT, padx=(6, 12))

        ttk.Button(
            ctrl_bar,
            text="Cargar Problema Térmico (4×4)",
            style="Secondary.TButton",
            command=self.cargar_problema_termico,
        ).pack(side=tk.LEFT)

        # Contenedor dinámico para la matriz A y el vector b
        self.grid_container = ttk.Frame(left_card, style="Card.TFrame", padding=(0, 8))
        self.grid_container.pack(fill=tk.X)

        # Parámetros numéricos
        param_frame = ttk.Frame(left_card, style="Card.TFrame", padding=(0, 10))
        param_frame.pack(fill=tk.X)

        ttk.Label(param_frame, text="Tolerancia:", style="Body.TLabel").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(param_frame, textvariable=self.tol_var, width=12, font=("Menlo", 10)).grid(
            row=0, column=1, sticky="w", padx=(8, 16)
        )

        ttk.Label(param_frame, text="Máx. iteraciones:", style="Body.TLabel").grid(row=0, column=2, sticky="w", pady=3)
        ttk.Entry(param_frame, textvariable=self.max_iter_var, width=8, font=("Menlo", 10)).grid(
            row=0, column=3, sticky="w", padx=(8, 0)
        )

        # Botones de ejecución
        btn_frame = ttk.Frame(left_card, style="Card.TFrame", padding=(0, 8))
        btn_frame.pack(fill=tk.X)

        ttk.Button(
            btn_frame,
            text="Resolver por Relajación",
            style="Primary.TButton",
            command=self.ejecutar_calculo,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        ttk.Button(
            btn_frame,
            text="Limpiar",
            style="Secondary.TButton",
            command=self.limpiar_campos,
        ).pack(side=tk.LEFT)

        # Diagnóstico de convergencia y resumen de solución
        ttk.Label(left_card, text="2. Diagnóstico y Solución Final", style="CardHeader.TLabel").pack(
            anchor="w", pady=(12, 4)
        )

        self.lbl_diagnostico = tk.Label(
            left_card,
            text="Listo para calcular.",
            bg="#EFF6FF",
            fg="#1E3A8A",
            font=("Helvetica", 9),
            wraplength=390,
            justify="left",
            padx=10,
            pady=8,
            relief="solid",
            bd=1,
        )
        self.lbl_diagnostico.pack(fill=tk.X, pady=(0, 8))

        self.txt_resultado = tk.Text(
            left_card,
            height=9,
            width=46,
            font=("Menlo", 10),
            bg="#F8FAFC",
            fg="#0F172A",
            relief="solid",
            bd=1,
            padx=8,
            pady=8,
            state="disabled",
        )
        self.txt_resultado.pack(fill=tk.BOTH, expand=True)

        # --- PANEL DERECHO: Gráficas + Tabla de Iteraciones ---
        right_col = ttk.Frame(body)
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        plot_card = ttk.Frame(right_col, style="Card.TFrame", padding=8)
        plot_card.pack(fill=tk.X, pady=(0, 12))
        self.plot_panel = ConvergencePlot(plot_card)
        self.plot_panel.pack(fill=tk.BOTH, expand=True)

        table_card = ttk.Frame(right_col, style="Card.TFrame", padding=10)
        table_card.pack(fill=tk.BOTH, expand=True)

        ttk.Label(table_card, text="3. Tabla de Iteraciones (Selección de Residuo Máximo)", style="CardHeader.TLabel").pack(
            anchor="w", pady=(0, 6)
        )

        tree_wrap = ttk.Frame(table_card, style="Card.TFrame")
        tree_wrap.pack(fill=tk.BOTH, expand=True)

        columnas = ("iter", "nodo", "res_anulado", "delta", "solucion", "max_res")
        self.tabla = ttk.Treeview(tree_wrap, columns=columnas, show="headings", height=10)

        self.tabla.heading("iter", text="Iter")
        self.tabla.heading("nodo", text="Variable")
        self.tabla.heading("res_anulado", text="Residuo rᵢ")
        self.tabla.heading("delta", text="Δxᵢ")
        self.tabla.heading("solucion", text="Vector Solución x⁽ᵏ⁾")
        self.tabla.heading("max_res", text="máx |r|")

        self.tabla.column("iter", width=55, anchor="center")
        self.tabla.column("nodo", width=75, anchor="center")
        self.tabla.column("res_anulado", width=105, anchor="e")
        self.tabla.column("delta", width=95, anchor="e")
        self.tabla.column("solucion", width=310, anchor="center")
        self.tabla.column("max_res", width=105, anchor="e")

        scroll_y = ttk.Scrollbar(tree_wrap, orient=tk.VERTICAL, command=self.tabla.yview)
        scroll_x = ttk.Scrollbar(tree_wrap, orient=tk.HORIZONTAL, command=self.tabla.xview)
        self.tabla.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)

        self.tabla.grid(row=0, column=0, sticky="nsew")
        scroll_y.grid(row=0, column=1, sticky="ns")
        scroll_x.grid(row=1, column=0, sticky="ew")

        tree_wrap.grid_rowconfigure(0, weight=1)
        tree_wrap.grid_columnconfigure(0, weight=1)

    def _construir_cuadricula(self, n: int) -> None:
        for widget in self.grid_container.winfo_children():
            widget.destroy()

        self.entries_A = []
        self.entries_b = []

        prefijo = "T" if self.modo_termico else "x"

        for j in range(n):
            ttk.Label(
                self.grid_container,
                text=f"{prefijo}{j + 1}",
                style="Body.TLabel",
                font=("Helvetica", 9, "bold"),
            ).grid(row=0, column=j, pady=(0, 4))

        ttk.Label(
            self.grid_container,
            text="b",
            style="Body.TLabel",
            font=("Helvetica", 9, "bold"),
        ).grid(row=0, column=n + 1, pady=(0, 4))

        for i in range(n):
            fila_entries = []
            for j in range(n):
                entry = ttk.Entry(self.grid_container, width=6, justify="center", font=("Menlo", 11))
                entry.grid(row=i + 1, column=j, padx=2, pady=2)
                fila_entries.append(entry)
            self.entries_A.append(fila_entries)

            ttk.Label(self.grid_container, text="=", style="Body.TLabel").grid(row=i + 1, column=n, padx=5)

            entry_b = ttk.Entry(self.grid_container, width=7, justify="center", font=("Menlo", 11))
            entry_b.grid(row=i + 1, column=n + 1, padx=2, pady=2)
            self.entries_b.append(entry_b)

    def _cambiar_dimension_manual(self) -> None:
        self.modo_termico = False
        self._construir_cuadricula(self.n_var.get())

    def cargar_problema_termico(self) -> None:
        """Precarga el sistema 4x4 de distribución térmica en habitación."""
        self.modo_termico = True
        self.n_var.set(4)
        self._construir_cuadricula(4)

        A_ejemplo = [
            [4, -1, -1, 0],
            [-1, 4, 0, -1],
            [-1, 0, 4, -1],
            [0, -1, -1, 4],
        ]
        b_ejemplo = [30, 30, 50, 50]

        for i in range(4):
            for j in range(4):
                self.entries_A[i][j].insert(0, str(A_ejemplo[i][j]))
            self.entries_b[i].insert(0, str(b_ejemplo[i]))

    def limpiar_campos(self) -> None:
        for fila in self.entries_A:
            for entry in fila:
                entry.delete(0, tk.END)
        for entry in self.entries_b:
            entry.delete(0, tk.END)

    def _leer_entradas(self) -> tuple[np.ndarray, np.ndarray, float, int]:
        n = self.n_var.get()
        A = np.zeros((n, n), dtype=np.float64)
        b = np.zeros(n, dtype=np.float64)

        for i in range(n):
            for j in range(n):
                val_str = self.entries_A[i][j].get().strip()
                if not val_str:
                    raise ValueError(f"Falta el coeficiente A[{i + 1},{j + 1}].")
                A[i, j] = float(val_str)

            b_str = self.entries_b[i].get().strip()
            if not b_str:
                raise ValueError(f"Falta el término independiente b[{i + 1}].")
            b[i] = float(b_str)

        tol = float(self.tol_var.get().strip())
        max_iter = int(self.max_iter_var.get().strip())

        if tol <= 0 or max_iter <= 0:
            raise ValueError("La tolerancia y las iteraciones deben ser positivas.")

        return A, b, tol, max_iter

    def ejecutar_calculo(self) -> None:
        try:
            A, b, tol, max_iter = self._leer_entradas()
        except ValueError as err:
            messagebox.showerror("Error de entrada", str(err))
            return

        es_valido, es_dominante, mensaje_val = validar_sistema(A, b)
        if not es_valido:
            messagebox.showerror("Sistema inválido", mensaje_val)
            return

        if es_dominante:
            self.lbl_diagnostico.configure(text=mensaje_val, bg="#ECFDF5", fg="#065F46")
        else:
            self.lbl_diagnostico.configure(text=mensaje_val, bg="#FFFBEB", fg="#92400E")

        prefijo = "T" if self.modo_termico else "x"
        resultado = resolver_relajacion_residuos(A, b, tol=tol, max_iter=max_iter, prefijo_var=prefijo)

        # Actualizar tabla
        for item in self.tabla.get_children():
            self.tabla.delete(item)

        for paso in resultado["historial"]:
            vec_str = "[" + ", ".join(f"{val:.4f}" for val in paso["x"]) + "]"
            self.tabla.insert(
                "",
                tk.END,
                values=(
                    paso["iteracion"],
                    paso["nodo_nombre"],
                    f"{paso['residuo_anulado']:+.5f}",
                    f"{paso['delta_x']:+.5f}",
                    vec_str,
                    f"{paso['max_res']:.6f}",
                ),
            )

        # Actualizar resumen textual
        self.txt_resultado.configure(state="normal")
        self.txt_resultado.delete("1.0", tk.END)

        estado = "CONVERGIÓ" if resultado["convergio"] else "NO CONVERGIÓ (límite alcanzado)"
        lineas = [
            f"Estado: {estado}",
            f"Iteraciones realizadas: {resultado['iteraciones']}",
            f"Residuo máximo final: {resultado['residuo_final']:.2e}",
            "-" * 42,
            "Solución aproximada:",
        ]
        unidad = " °C" if self.modo_termico else ""
        for idx, val in enumerate(resultado["solucion"]):
            lineas.append(f"  {prefijo}{idx + 1} = {val:.6f}{unidad}")

        self.txt_resultado.insert("1.0", "\n".join(lineas))
        self.txt_resultado.configure(state="disabled")

        # Actualizar gráficas
        self.plot_panel.actualizar_graficas(
            resultado["historial"],
            resultado["solucion"],
            tol=tol,
            modo_termico=self.modo_termico,
        )