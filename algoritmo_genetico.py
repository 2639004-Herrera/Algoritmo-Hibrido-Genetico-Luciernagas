from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from math import cos, hypot, isfinite, radians, sin
from random import Random


Celda = tuple[int, int]
Camara = tuple[int, int, int]
Cromosoma = list[Camara]
ORIENTACIONES = tuple(range(0, 360, 45))
DIRECCIONES = {
    angulo: (cos(radians(angulo)), sin(radians(angulo)))
    for angulo in ORIENTACIONES
}


@dataclass(frozen=True)
class Escenario:
    ancho: int = 12
    alto: int = 8
    paredes: frozenset[Celda] = frozenset()

    def __post_init__(self):
        if type(self.ancho) is not int or type(self.alto) is not int:
            raise ValueError("El ancho y el alto deben ser enteros.")
        if min(self.ancho, self.alto) < 1:
            raise ValueError("El ancho y el alto deben ser positivos.")
        object.__setattr__(self, "paredes", frozenset(self.paredes))
        for x, y in self.paredes:
            if (type(x) is not int or type(y) is not int
                    or not (0 <= x < self.ancho and 0 <= y < self.alto)):
                raise ValueError("Hay una pared fuera de la cuadrícula.")

    @cached_property
    def libres(self) -> tuple[Celda, ...]:
        # El orden por filas hace reproducible el muestreo de posiciones.
        return tuple(
            (x, y) for y in range(self.alto) for x in range(self.ancho)
            if (x, y) not in self.paredes
        )

    @cached_property
    def conjunto_libre(self) -> frozenset[Celda]:
        return frozenset(self.libres)


def linea_despejada(origen: Celda, destino: Celda,
                    paredes: frozenset[Celda]) -> bool:
    """Recorre las celdas que toca un segmento entre dos centros libres."""
    if not paredes:
        return True
    x, y = origen
    destino_x, destino_y = destino
    dx, dy = abs(destino_x - x), abs(destino_y - y)
    paso_x = 1 if destino_x > x else -1
    paso_y = 1 if destino_y > y else -1
    cruces_x = cruces_y = 0

    while cruces_x < dx or cruces_y < dy:
        # Compara los tiempos de cruce de los bordes sin dividir ni redondear.
        borde_x = (2 * cruces_x + 1) * dy
        borde_y = (2 * cruces_y + 1) * dx
        if borde_x == borde_y:
            # Un cruce por vértice toca las dos celdas laterales.
            if (x + paso_x, y) in paredes or (x, y + paso_y) in paredes:
                return False
        if borde_x <= borde_y:
            x += paso_x
            cruces_x += 1
        if borde_y <= borde_x:
            y += paso_y
            cruces_y += 1
        if (x, y) in paredes:
            return False
    return True


class ModeloCobertura:
    """Guarda las celdas visibles de cada cámara evaluada en un escenario fijo."""

    def __init__(self, escenario: Escenario, alcance: float, angulo_vision: float):
        if not isfinite(alcance) or alcance <= 0:
            raise ValueError("El alcance debe ser positivo y finito.")
        if not 0 < angulo_vision <= 360:
            raise ValueError("El ángulo de visión debe estar entre 0° y 360° (sin incluir 0°).")
        self.escenario = escenario
        self._cache: dict[Camara, frozenset[Celda]] = {}
        self._desplazamientos: dict[int, list[Celda]] = {
            orientacion: [] for orientacion in ORIENTACIONES
        }
        max_x = min(int(alcance), escenario.ancho - 1)
        max_y = min(int(alcance), escenario.alto - 1)
        cos_limite = cos(radians(angulo_vision / 2))

        # La distancia y el ángulo dependen solo del desplazamiento relativo.
        for dy in range(-max_y, max_y + 1):
            for dx in range(-max_x, max_x + 1):
                distancia = hypot(dx, dy)
                if not 0 < distancia <= alcance:
                    continue
                for orientacion, (ux, uy) in DIRECCIONES.items():
                    cos_celda = (dx * ux + dy * uy) / distancia
                    if cos_celda >= cos_limite - 1e-12:
                        self._desplazamientos[orientacion].append((dx, dy))

    def _visible_desde(self, camara: Camara) -> frozenset[Celda]:
        if camara not in self._cache:
            x, y, orientacion = camara
            origen = (x, y)
            visibles = {origen}
            for dx, dy in self._desplazamientos[orientacion]:
                destino = (x + dx, y + dy)
                if destino in self.escenario.conjunto_libre and linea_despejada(
                    origen, destino, self.escenario.paredes
                ):
                    visibles.add(destino)
            self._cache[camara] = frozenset(visibles)
        return self._cache[camara]

    def celdas_cubiertas(self, camaras: Sequence[Camara]) -> frozenset[Celda]:
        ocupadas = set()
        cubiertas = set()
        for x, y, orientacion in camaras:
            celda = (x, y)
            if (type(x) is not int or type(y) is not int
                    or celda not in self.escenario.conjunto_libre):
                raise ValueError("Cada cámara debe ocupar una celda libre de la cuadrícula.")
            if celda in ocupadas:
                raise ValueError("Dos cámaras no pueden ocupar la misma celda.")
            if orientacion not in ORIENTACIONES:
                raise ValueError("La orientación de cada cámara debe ser un múltiplo de 45° entre 0° y 315°.")
            ocupadas.add(celda)
            cubiertas.update(self._visible_desde((x, y, orientacion)))
        return frozenset(cubiertas)

    def porcentaje(self, camaras: Sequence[Camara]) -> float:
        cubiertas = self.celdas_cubiertas(camaras)
        total_libres = len(self.escenario.libres)
        return 100 * len(cubiertas) / total_libres if total_libres else 0.0


def calcular_cobertura(escenario: Escenario, camaras: Sequence[Camara],
                       alcance: float = 5, angulo_vision: float = 90) -> float:
    """Calcula el porcentaje de cobertura con las paredes del escenario."""
    return ModeloCobertura(escenario, alcance, angulo_vision).porcentaje(camaras)


@dataclass(frozen=True)
class ParametrosGeneticos:
    poblacion: int = 25
    generaciones: int = 40
    prob_cruza: float = 0.8
    prob_mutacion: float = 0.2
    torneo: int = 3
    elite: int = 2
    semilla: int = 42

    def __post_init__(self):
        if self.generaciones < 0 or self.poblacion < 2:
            raise ValueError("Se requieren al menos dos individuos y cero o más generaciones.")
        if not 1 <= self.torneo <= self.poblacion or not 1 <= self.elite <= self.poblacion:
            raise ValueError("El torneo y la élite deben tener entre 1 y el tamaño de la población.")
        if not 0 <= self.prob_cruza <= 1 or not 0 <= self.prob_mutacion <= 1:
            raise ValueError("Las probabilidades deben estar entre 0 y 1.")


def generar_poblacion(escenario: Escenario, cantidad: int, tamano: int,
                      azar: Random) -> list[Cromosoma]:
    if not 1 <= cantidad <= len(escenario.libres):
        raise ValueError("La cantidad de cámaras debe estar entre 1 y el número de celdas libres.")
    return [
        [(x, y, azar.choice(ORIENTACIONES)) for x, y in azar.sample(escenario.libres, cantidad)]
        for _ in range(tamano)
    ]


def seleccionar_por_torneo(evaluados: list[tuple[float, Cromosoma]],
                           tamano: int, azar: Random) -> Cromosoma:
    participantes = azar.sample(evaluados, tamano)
    return max(participantes, key=lambda evaluado: evaluado[0])[1]


def reparar(cromosoma: Cromosoma, escenario: Escenario, azar: Random) -> Cromosoma:
    # Reserva primero todas las posiciones válidas para preservar genes heredados.
    reparado = cromosoma.copy()
    ocupadas = set()
    indices_invalidos = []
    for indice, (x, y, orientacion) in enumerate(cromosoma):
        celda = (x, y)
        if orientacion not in ORIENTACIONES:
            orientacion = azar.choice(ORIENTACIONES)
            reparado[indice] = (x, y, orientacion)
        if celda not in escenario.conjunto_libre or celda in ocupadas:
            indices_invalidos.append(indice)
        else:
            ocupadas.add(celda)

    if indices_invalidos:
        disponibles = [celda for celda in escenario.libres if celda not in ocupadas]
        posiciones = azar.sample(disponibles, len(indices_invalidos))
        for indice, (x, y) in zip(indices_invalidos, posiciones):
            reparado[indice] = (x, y, reparado[indice][2])
    return reparado


def cruzar(padre_a: Cromosoma, padre_b: Cromosoma,
           escenario: Escenario, azar: Random) -> Cromosoma:
    if len(padre_a) == 1:
        return azar.choice((padre_a, padre_b)).copy()
    corte = azar.randrange(1, len(padre_a))
    hijo = padre_a[:corte] + padre_b[corte:]
    return reparar(hijo, escenario, azar)


def mutar(cromosoma: Cromosoma, escenario: Escenario,
          probabilidad: float, azar: Random) -> Cromosoma:
    mutado = cromosoma.copy()
    ocupadas = {(x, y) for x, y, _ in mutado}
    for indice, (x, y, orientacion) in enumerate(mutado):
        if azar.random() >= probabilidad:
            continue
        mover = azar.choice((True, False))
        if mover and len(ocupadas) < len(escenario.libres):
            disponibles = [celda for celda in escenario.libres if celda not in ocupadas]
            nuevo_x, nuevo_y = azar.choice(disponibles)
            ocupadas.remove((x, y))
            ocupadas.add((nuevo_x, nuevo_y))
            mutado[indice] = (nuevo_x, nuevo_y, orientacion)
        else:
            alternativas = [angulo for angulo in ORIENTACIONES if angulo != orientacion]
            mutado[indice] = (x, y, azar.choice(alternativas))
    return mutado

