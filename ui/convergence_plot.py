import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class ConvergencePlot(ttk.Frame):
    """Panel gráfico con curva de convergencia y visualización de resultados."""

    def __init__(self, parent: tk.Widget):
        super().__init__(parent)

        self.figure = Figure(figsize=(8.2, 3.6), dpi=100, facecolor="#FFFFFF")
        self.ax_conv = self.figure.add_subplot(121)
        self.ax_res = self.figure.add_subplot(122)
        self.figure.subplots_adjust(left=0.09, right=0.96, top=0.84, bottom=0.18, wspace=0.30)

        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._dibujar_estado_inicial()

    def _dibujar_estado_inicial(self) -> None:
        self.ax_conv.clear()
        self.ax_res.clear()

        self.ax_conv.set_title("Convergencia del Residuo Máximo", fontsize=10, fontweight="bold", color="#1B365D")
        self.ax_conv.set_xlabel("Iteración", fontsize=9)
        self.ax_conv.set_ylabel("máx |rᵢ|", fontsize=9)
        self.ax_conv.grid(True, linestyle="--", alpha=0.4)

        self.ax_res.set_title("Distribución de Solución", fontsize=10, fontweight="bold", color="#1B365D")
        self.ax_res.text(
            0.5,
            0.5,
            "Presiona 'Resolver' para visualizar",
            ha="center",
            va="center",
            fontsize=9,
            color="#64748B",
        )
        self.ax_res.set_xticks([])
        self.ax_res.set_yticks([])

        self.canvas.draw()

    def actualizar_graficas(
        self,
        historial: list[dict],
        solucion: np.ndarray,
        tol: float,
        modo_termico: bool = True,
    ) -> None:
        iteraciones = [paso["iteracion"] for paso in historial]
        residuos = [paso["max_res"] for paso in historial]

        # --- Subgráfica 1: Curva de convergencia ---
        self.ax_conv.clear()
        self.ax_conv.plot(
            iteraciones,
            residuos,
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            color="#1B365D",
            label="máx |rᵢ|",
        )
        self.ax_conv.axhline(
            tol,
            color="#C0392B",
            linestyle="--",
            linewidth=1.1,
            label=f"Tolerancia ({tol:.0e})",
        )
        self.ax_conv.set_title("Convergencia del Residuo Máximo", fontsize=10, fontweight="bold", color="#1B365D")
        self.ax_conv.set_xlabel("Iteración", fontsize=9)
        self.ax_conv.set_ylabel("máx |rᵢ|", fontsize=9)
        self.ax_conv.grid(True, linestyle="--", alpha=0.4)
        self.ax_conv.legend(fontsize=8, loc="upper right")

        # --- Subgráfica 2: Mapa térmico 2x2 o barras de incógnitas ---
        self.ax_res.clear()
        if modo_termico and len(solucion) == 4:
            malla = solucion.reshape((2, 2))
            im = self.ax_res.imshow(malla, cmap="coolwarm", vmin=10, vmax=30)

            etiquetas = [["T1", "T2"], ["T3", "T4"]]
            for i in range(2):
                for j in range(2):
                    self.ax_res.text(
                        j,
                        i,
                        f"{etiquetas[i][j]}\n{malla[i, j]:.2f} °C",
                        ha="center",
                        va="center",
                        fontsize=10,
                        fontweight="bold",
                        color="#0F172A",
                    )

            self.ax_res.set_title("Equilibrio Térmico (Norte 10°C / Sur 30°C)", fontsize=9.5, fontweight="bold", color="#1B365D")
            self.ax_res.set_xticks([0, 1])
            self.ax_res.set_xticklabels(["Oeste (20°C)", "Este (20°C)"], fontsize=8)
            self.ax_res.set_yticks([0, 1])
            self.ax_res.set_yticklabels(["Fila Sup.", "Fila Inf."], fontsize=8)
        else:
            indices = [f"x{i + 1}" for i in range(len(solucion))]
            barras = self.ax_res.bar(indices, solucion, color="#2E6B9E", width=0.55)
            self.ax_res.set_title("Vector Solución Final", fontsize=10, fontweight="bold", color="#1B365D")
            self.ax_res.set_ylabel("Valor", fontsize=9)
            self.ax_res.grid(True, axis="y", linestyle="--", alpha=0.4)
            for barra in barras:
                altura = barra.get_height()
                self.ax_res.text(
                    barra.get_x() + barra.get_width() / 2.0,
                    altura,
                    f"{altura:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        self.canvas.draw()