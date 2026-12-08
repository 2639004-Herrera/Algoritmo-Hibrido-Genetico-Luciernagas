import tkinter as tk
from queue import Empty, Queue
from threading import Thread
from tkinter import messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from algoritmo_genetico import DIRECCIONES, Escenario, ModeloCobertura, ParametrosGeneticos
from hibrido import ResultadoHibrido, optimizar_hibrido


LIBRE = "#edf1f4"
CUBIERTA = "#91d3c5"
PARED = "#495a68"
CAMARA = "#173e61"
CUADRICULA = "#c6d0d8"
MAX_DIMENSION = 25
MAX_CAMARAS = 12
MAX_ALCANCE = 40
MAX_GENERACIONES = 200

CAMPOS = (
    ("ancho", "Ancho (m)", "12"),
    ("alto", "Alto (m)", "8"),
    ("camaras", "Número de cámaras", "3"),
    ("alcance", "Alcance (m)", "5"),
    ("angulo", "Ángulo de visión (°)", "90"),
    ("generaciones", "Generaciones", "40"),
)


def dibujar_distribucion(eje, escenario, camaras, cubiertas, titulo):
    matriz = [
        [2 if (x, y) in escenario.paredes else int((x, y) in cubiertas)
         for x in range(escenario.ancho)]
        for y in range(escenario.alto)
    ]
    eje.imshow(
        matriz, cmap=ListedColormap([LIBRE, CUBIERTA, PARED]), vmin=0, vmax=2,
        origin="lower", extent=(0, escenario.ancho, 0, escenario.alto),
        interpolation="nearest",
    )
    for x, y, orientacion in camaras:
        ux, uy = DIRECCIONES[orientacion]
        centro_x, centro_y = x + 0.5, y + 0.5
        eje.plot(centro_x, centro_y, "o", color=CAMARA, markersize=3, zorder=3)
        eje.quiver(
            centro_x, centro_y, 0.42 * ux, 0.42 * uy, color=CAMARA,
            angles="xy", scale_units="xy", scale=1, width=0.010, zorder=3,
        )

    eje.set(title=titulo, xlabel="x (m)", ylabel="y (m)")
    eje.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    eje.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    eje.set_xticks(range(escenario.ancho + 1), minor=True)
    eje.set_yticks(range(escenario.alto + 1), minor=True)
    eje.grid(which="both", color="#8392a0", alpha=0.35, linewidth=0.5)
    eje.tick_params(which="major", labelsize=8)
    eje.tick_params(which="minor", length=0)


class PanelLuciernagas(ttk.Frame):
    def __init__(self, padre):
        super().__init__(padre, padding=5)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        selector = ttk.Frame(self)
        selector.grid(row=0, column=0, sticky="ew", pady=(3, 5))
        ttk.Label(selector, text="Generación").pack(side="left", padx=(0, 6))
        self.generacion = ttk.Combobox(selector, width=6, state="disabled")
        self.generacion.pack(side="left")
        self.generacion.bind("<<ComboboxSelected>>", self.mostrar_generacion)
        self.resumen = ttk.Label(selector)
        self.resumen.pack(side="left", padx=(14, 0))

        columnas = (
            ("individuo", "Individuo", 80), ("antes", "Antes", 90),
            ("propuesta", "Propuesta", 90), ("decision", "Decisión", 115),
            ("maximo", "Nuevo máximo", 107),
        )
        self.tabla = ttk.Treeview(self, columns=[columna for columna, _, _ in columnas],
                                 show="headings", selectmode="browse", height=5)
        for columna, titulo, ancho in columnas:
            self.tabla.heading(columna, text=titulo)
            self.tabla.column(columna, width=ancho, minwidth=72, anchor="center")
        self.tabla.grid(row=1, column=0, sticky="ew")
        self.tabla.bind("<<TreeviewSelect>>", self.mostrar_individuo)

        self.detalle = ttk.Label(self)
        self.detalle.grid(row=2, column=0, sticky="w", pady=6)
        self.figura = Figure(figsize=(7, 3), dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figura, master=self)
        self.canvas.get_tk_widget().grid(row=3, column=0, sticky="nsew")
        self.resultado: ResultadoHibrido | None = None
        self.modelo: ModeloCobertura | None = None
        self.borrar()

    def borrar(self):
        self.resultado = None
        self.modelo = None
        self.generacion.configure(values=(), state="disabled")
        self.generacion.set("")
        self.tabla.delete(*self.tabla.get_children())
        self.resumen.configure(text="")
        self.detalle.configure(text="")
        self.figura.clear()
        self.figura.text(0.5, 0.5, "Ejecuta el híbrido para revisar sus intervenciones.",
                         ha="center", va="center", color=PARED, fontsize=10)
        self.canvas.draw_idle()

    def cargar(self, resultado: ResultadoHibrido):
        if not resultado.generaciones_fa:
            self.borrar()
            return
        self.resultado = resultado
        self.modelo = ModeloCobertura(resultado.escenario, resultado.alcance,
                                      resultado.angulo_vision)
        self.generacion.configure(
            values=[str(registro.numero) for registro in resultado.generaciones_fa],
            state="readonly",
        )
        self.generacion.current(0)
        self.mostrar_generacion()

    def mostrar_generacion(self, _evento=None):
        if self.resultado is None or self.generacion.current() < 0:
            return
        registro = self.resultado.generaciones_fa[self.generacion.current()]
        self.tabla.delete(*self.tabla.get_children())
        for dato in registro.intervenciones:
            if dato.referencia is None:
                decision = "Sin referencia"
                propuesta = "—"
            else:
                decision = "Aceptada" if dato.aceptada else "Rechazada"
                propuesta = f"{dato.cobertura_propuesta:.2f} %".replace(".", ",")
            self.tabla.insert(
                "", "end", iid=str(dato.individuo),
                values=(dato.individuo, f"{dato.cobertura_antes:.2f} %".replace(".", ","),
                        propuesta, decision, "Sí" if dato.nuevo_maximo else "—"),
            )
        self.resumen.configure(
            text=f"Aceptadas en la generación: {registro.aceptadas}  ·  "
                 f"En toda la ejecución: {self.resultado.total_aceptadas}",
        )
        primero = self.tabla.get_children()[0]
        self.tabla.selection_set(primero)
        self.tabla.focus(primero)
        self.mostrar_individuo()

    def mostrar_individuo(self, _evento=None):
        seleccion = self.tabla.selection()
        resultado, modelo = self.resultado, self.modelo
        indice_generacion = self.generacion.current()
        if resultado is None or modelo is None or not seleccion or indice_generacion < 0:
            return
        registro = resultado.generaciones_fa[indice_generacion]
        individuo = int(seleccion[0])
        dato = next(dato for dato in registro.intervenciones if dato.individuo == individuo)
        if dato.referencia is None:
            texto = f"Individuo {individuo} · Sin referencia superior · Se conserva la distribución anterior."
            titulo = "Después del FA · sin movimiento"
        elif dato.aceptada:
            texto = f"Individuo {individuo} · Referencia {dato.referencia} · Se incorpora la propuesta."
            if dato.nuevo_maximo:
                texto += " Nuevo máximo global."
            titulo = "Propuesta después del FA · aceptada"
        else:
            texto = f"Individuo {individuo} · Referencia {dato.referencia} · Se conserva la distribución anterior."
            titulo = "Propuesta después del FA · rechazada"
        self.detalle.configure(text=texto)

        self.figura.clear()
        antes, despues = self.figura.subplots(1, 2)
        escenario = resultado.escenario
        dibujar_distribucion(antes, escenario, dato.antes,
                             modelo.celdas_cubiertas(dato.antes), "Distribución antes del FA")
        dibujar_distribucion(despues, escenario, dato.propuesta,
                             modelo.celdas_cubiertas(dato.propuesta), titulo)
        self.canvas.draw_idle()


class Aplicacion:
    def __init__(self, raiz: tk.Tk):
        self.raiz = raiz
        raiz.title("Optimización híbrida de cámaras (AG + FA)")
        raiz.geometry("1080x700")
        raiz.minsize(920, 650)
        raiz.columnconfigure(1, weight=1)
        raiz.rowconfigure(0, weight=1)

        self.ancho, self.alto = 12, 8
        self.paredes = set()
        self.resultado: ResultadoHibrido | None = None
        self.respuestas = Queue()
        self.campos = {nombre: tk.StringVar(raiz, value=valor) for nombre, _, valor in CAMPOS}
        self.estado = tk.StringVar(raiz, value="Listo para ejecutar")
        self.controles = []

        lateral = ttk.Frame(raiz, padding=(12, 12, 0, 12))
        lateral.grid(row=0, column=0, sticky="ns")
        lateral.columnconfigure(0, weight=1)
        lateral.rowconfigure(1, weight=1)
        self._crear_configuracion(lateral)
        self._crear_editor(lateral)
        self._crear_resultados()
        for nombre in ("camaras", "alcance", "angulo", "generaciones"):
            self.campos[nombre].trace_add("write", self._parametros_editados)

    def _crear_configuracion(self, lateral):
        seccion = ttk.LabelFrame(lateral, text="Configuración", padding=10)
        seccion.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        for fila, (nombre, etiqueta, _) in enumerate(CAMPOS):
            ttk.Label(seccion, text=etiqueta).grid(row=fila, column=0, sticky="w", pady=3)
            entrada = ttk.Entry(seccion, textvariable=self.campos[nombre], width=11)
            entrada.grid(row=fila, column=1, sticky="ew", padx=(8, 0), pady=3)
            self.controles.append(entrada)

        botones = ttk.Frame(seccion)
        botones.grid(row=len(CAMPOS), column=0, columnspan=2, sticky="ew", pady=(8, 0))
        opciones = (
            ("Aplicar dimensiones", self.aplicar_dimensiones),
            ("Ejecutar algoritmo", self.ejecutar),
            ("Reiniciar", self.reiniciar),
            ("Limpiar paredes", self.limpiar_paredes),
        )
        self.botones = {}
        for indice, (etiqueta, comando) in enumerate(opciones):
            boton = ttk.Button(botones, text=etiqueta, command=comando)
            boton.grid(row=indice // 2, column=indice % 2, sticky="ew", padx=2, pady=2)
            self.botones[etiqueta] = boton
            self.controles.append(boton)
        botones.columnconfigure((0, 1), weight=1)

    def _crear_editor(self, lateral):
        seccion = ttk.LabelFrame(lateral, text="Editor de paredes", padding=10)
        seccion.grid(row=1, column=0, sticky="nsew")
        seccion.columnconfigure(0, weight=1)
        seccion.rowconfigure(1, weight=1)
        ttk.Label(seccion, text="Haz clic en una celda para cambiarla.").grid(sticky="w")
        self.editor = tk.Canvas(seccion, width=240, height=200, background="white",
                                highlightthickness=1, highlightbackground=CUADRICULA)
        self.editor.grid(row=1, column=0, sticky="nsew", pady=(8, 6))
        self.resumen_editor = ttk.Label(seccion)
        self.resumen_editor.grid(row=2, column=0, sticky="w")
        self.editor.bind("<Configure>", self.dibujar_editor)
        self.editor.bind("<Button-1>", self.alternar_pared)
        self.en_ejecucion = False

    def _crear_resultados(self):
        seccion = ttk.LabelFrame(self.raiz, text="Resultados", padding=10)
        seccion.grid(row=0, column=1, sticky="nsew", padx=12, pady=12)
        seccion.columnconfigure(0, weight=1)
        seccion.rowconfigure(2, weight=1)

        resumen = ttk.Frame(seccion, padding=(0, 0, 0, 8))
        resumen.grid(row=0, column=0, sticky="ew")
        self.metricas = []
        etiquetas = ("Cobertura inicial", "Cobertura final", "Diferencia (pp)",
                     "Cámaras", "Generaciones")
        for columna, etiqueta in enumerate(etiquetas):
            resumen.columnconfigure(columna, weight=1, uniform="metrica")
            ttk.Label(resumen, text=etiqueta).grid(row=0, column=columna)
            valor = tk.StringVar(self.raiz, value="—")
            ttk.Label(resumen, textvariable=valor, font=("Segoe UI", 13, "bold")).grid(
                row=1, column=columna, pady=(2, 0),
            )
            self.metricas.append(valor)

        leyenda = ttk.Frame(seccion)
        leyenda.grid(row=1, column=0, pady=(0, 4))
        for color, etiqueta in ((LIBRE, "Sin cobertura"), (CUBIERTA, "Cubierta"),
                                (PARED, "Pared"), (CAMARA, "Cámara y orientación")):
            muestra = tk.Canvas(leyenda, width=13, height=13, highlightthickness=0,
                               background=color)
            muestra.pack(side="left", padx=(10, 3))
            ttk.Label(leyenda, text=etiqueta).pack(side="left")

        pestanas = ttk.Notebook(seccion)
        pestanas.grid(row=2, column=0, sticky="nsew")
        general = ttk.Frame(pestanas)
        pestanas.add(general, text="Resultados generales")
        self.panel_fa = PanelLuciernagas(pestanas)
        pestanas.add(self.panel_fa, text="Intervención del algoritmo de luciérnagas")

        self.figura = Figure(figsize=(7, 5), dpi=100, layout="constrained")
        self.canvas_graficas = FigureCanvasTkAgg(self.figura, master=general)
        self.canvas_graficas.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(seccion, textvariable=self.estado).grid(row=3, column=0, sticky="w", pady=(8, 0))
        self._mostrar_figura_vacia()

    def _mostrar_figura_vacia(self):
        self.figura.clear()
        self.figura.text(0.5, 0.5, "Ejecuta el algoritmo para comparar la cobertura.",
                         ha="center", va="center", color=PARED, fontsize=11)
        self.canvas_graficas.draw_idle()

    def dibujar_editor(self, _evento=None):
        ancho_canvas = self.editor.winfo_width()
        alto_canvas = self.editor.winfo_height()
        lado = max(1, min((ancho_canvas - 12) // self.ancho, (alto_canvas - 12) // self.alto))
        inicio_x = (ancho_canvas - lado * self.ancho) // 2
        inicio_y = (alto_canvas - lado * self.alto) // 2
        self.geometria_editor = (inicio_x, inicio_y, lado)
        self.editor.delete("all")
        for fila in range(self.alto):
            for x in range(self.ancho):
                x0, y0 = inicio_x + x * lado, inicio_y + fila * lado
                celda = (x, self.alto - 1 - fila)
                color = PARED if celda in self.paredes else LIBRE
                self.editor.create_rectangle(x0, y0, x0 + lado, y0 + lado,
                                             fill=color, outline=CUADRICULA)
        libres = self.ancho * self.alto - len(self.paredes)
        self.resumen_editor.configure(text=f"{libres} celdas libres · {len(self.paredes)} de pared")

    def alternar_pared(self, evento):
        if self.en_ejecucion:
            return
        inicio_x, inicio_y, lado = self.geometria_editor
        x = (evento.x - inicio_x) // lado
        y = self.alto - 1 - (evento.y - inicio_y) // lado
        if 0 <= x < self.ancho and 0 <= y < self.alto:
            self.paredes.symmetric_difference_update({(x, y)})
            self.dibujar_editor()
            self._invalidar("Paredes modificadas. Ejecuta una nueva simulación.")

    def _invalidar(self, estado):
        if self.resultado is not None:
            self.resultado = None
            for valor in self.metricas:
                valor.set("—")
            self._mostrar_figura_vacia()
            self.panel_fa.borrar()
        self.estado.set(estado)

    def _parametros_editados(self, *_args):
        if self.resultado is not None:
            self._invalidar("Parámetros modificados. Ejecuta una nueva simulación.")

    def _entero(self, nombre, etiqueta, maximo):
        try:
            valor = int(self.campos[nombre].get())
        except ValueError:
            valor = 0
        if not 1 <= valor <= maximo:
            raise ValueError(f"{etiqueta} debe ser un entero entre 1 y {maximo}.")
        return valor

    def _decimal(self, nombre, etiqueta, maximo, unidad):
        try:
            valor = float(self.campos[nombre].get().replace(",", "."))
        except ValueError:
            valor = 0
        if not 0 < valor <= maximo:
            raise ValueError(f"{etiqueta} debe ser mayor que 0 y como máximo {maximo} {unidad}.")
        return valor

    def _leer_dimensiones(self):
        return (self._entero("ancho", "El ancho", MAX_DIMENSION),
                self._entero("alto", "El alto", MAX_DIMENSION))

    def _mostrar_error(self, mensaje):
        self.estado.set(mensaje)
        messagebox.showerror("Optimización de cámaras", mensaje, parent=self.raiz)

    def aplicar_dimensiones(self):
        try:
            ancho, alto = self._leer_dimensiones()
        except ValueError as error:
            self._mostrar_error(str(error))
            return
        if (ancho, alto) != (self.ancho, self.alto):
            self.ancho, self.alto = ancho, alto
            self.paredes.clear()
            self.dibujar_editor()
            self._invalidar("Dimensiones aplicadas. La cuadrícula está vacía de paredes.")

    def limpiar_paredes(self):
        if self.paredes:
            self.paredes.clear()
            self.dibujar_editor()
            self._invalidar("Paredes eliminadas. Ejecuta una nueva simulación.")

    def reiniciar(self):
        self._invalidar("Listo para ejecutar")
        for nombre, _, valor in CAMPOS:
            self.campos[nombre].set(valor)
        self.ancho, self.alto = 12, 8
        self.paredes.clear()
        self.dibujar_editor()

    def ejecutar(self):
        try:
            if self._leer_dimensiones() != (self.ancho, self.alto):
                raise ValueError("Aplica las dimensiones antes de ejecutar el algoritmo.")
            cantidad = self._entero("camaras", "El número de cámaras", MAX_CAMARAS)
            alcance = self._decimal("alcance", "El alcance", MAX_ALCANCE, "m")
            angulo = self._decimal("angulo", "El ángulo de visión", 360, "grados")
            generaciones = self._entero("generaciones", "El número de generaciones", MAX_GENERACIONES)
            escenario = Escenario(self.ancho, self.alto, frozenset(self.paredes))
            if cantidad > len(escenario.libres):
                raise ValueError("El número de cámaras supera la cantidad de celdas libres.")
        except ValueError as error:
            self._mostrar_error(str(error))
            return

        self._invalidar("Simulación en curso…")
        self._bloquear_controles(True)
        parametros = ParametrosGeneticos(generaciones=generaciones)
        # El hilo calcula sobre una copia fija del escenario. Tk se actualiza desde la ventana.
        Thread(target=self._calcular, args=(escenario, cantidad, alcance, angulo, parametros),
               daemon=True).start()
        self.raiz.after(50, self._consultar_resultado, escenario)

    def _bloquear_controles(self, bloquear):
        self.en_ejecucion = bloquear
        for control in self.controles:
            control.state(["disabled" if bloquear else "!disabled"])

    def _calcular(self, escenario, cantidad, alcance, angulo, parametros):
        try:
            self.respuestas.put(optimizar_hibrido(escenario, cantidad, alcance, angulo, parametros))
        except Exception as error:
            self.respuestas.put(error)

    def _consultar_resultado(self, escenario):
        try:
            respuesta = self.respuestas.get_nowait()
        except Empty:
            self.raiz.after(50, self._consultar_resultado, escenario)
            return
        self._bloquear_controles(False)
        if isinstance(respuesta, Exception):
            self._mostrar_error(str(respuesta))
            return
        self._mostrar_resultado(escenario, respuesta)

    def _mostrar_resultado(self, escenario, resultado):
        self.resultado = resultado
        inicial, final = resultado.historial[0], resultado.historial[-1]
        generaciones = len(resultado.historial) - 1
        valores = (f"{inicial:.2f} %", f"{final:.2f} %", f"{final - inicial:+.2f}",
                   str(len(resultado.final)), str(generaciones))
        for variable, valor in zip(self.metricas, valores):
            variable.set(valor.replace(".", ","))

        self.figura.clear()
        grilla = self.figura.add_gridspec(2, 2, height_ratios=(3, 2))
        dibujar_distribucion(self.figura.add_subplot(grilla[0, 0]), escenario,
                             resultado.inicial, resultado.cubiertas_inicial, "Distribución inicial")
        dibujar_distribucion(self.figura.add_subplot(grilla[0, 1]), escenario,
                             resultado.final, resultado.cubiertas_final, "Mejor distribución final")
        evolucion = self.figura.add_subplot(grilla[1, :])
        evolucion.plot(range(generaciones + 1), resultado.historial, color=CAMARA, linewidth=1.8)
        maximos_fa = [
            registro.numero for registro in resultado.generaciones_fa
            if any(dato.nuevo_maximo for dato in registro.intervenciones)
        ]
        if maximos_fa:
            evolucion.scatter(maximos_fa, [resultado.historial[n] for n in maximos_fa],
                              color="#98721b", s=25, zorder=3, label="Nuevo máximo por FA")
            evolucion.legend(loc="lower right", fontsize=8)
        evolucion.set(title="Evolución de la cobertura", xlabel="Generación",
                      ylabel="Cobertura (%)", xlim=(0, generaciones), ylim=(0, 100))
        evolucion.xaxis.set_major_locator(MaxNLocator(8, integer=True))
        evolucion.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        evolucion.tick_params(labelsize=8)
        evolucion.grid(alpha=0.25)
        self.canvas_graficas.draw_idle()
        self.panel_fa.cargar(resultado)
        self.estado.set("Simulación completada")


if __name__ == "__main__":
    ventana = tk.Tk()
    Aplicacion(ventana)
    ventana.mainloop()
