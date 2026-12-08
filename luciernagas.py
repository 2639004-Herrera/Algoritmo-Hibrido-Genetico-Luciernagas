"""Atracción entre distribuciones de cámaras en una cuadrícula discreta."""

from dataclasses import dataclass
from math import exp, isfinite
from random import Random

from algoritmo_genetico import Camara, Cromosoma, Escenario


@dataclass(frozen=True)
class ParametrosLuciernagas:
    beta_0: float = 0.85
    gamma: float = 1.25
    alfa: float = 0.45

    def __post_init__(self):
        if not 0 < self.beta_0 <= 1:
            raise ValueError("Beta inicial debe estar entre 0 y 1, sin incluir 0.")
        if not (isfinite(self.gamma) and self.gamma > 0):
            raise ValueError("Gamma debe ser positivo y finito.")
        if not (isfinite(self.alfa) and self.alfa >= 0):
            raise ValueError("Alfa debe ser no negativo y finito.")


def delta_angular(origen: int, destino: int) -> int:
    """Giro firmado más corto, con -180° como desempate."""
    return (destino - origen + 180) % 360 - 180


def _asignacion_minima(costes: list[list[float]]) -> list[int]:
    """Devuelve la columna de cada fila con el algoritmo húngaro (O(n³))."""
    cantidad = len(costes)
    potencial_fila = [0.0] * (cantidad + 1)
    potencial_columna = [0.0] * (cantidad + 1)
    fila_asignada = [0] * (cantidad + 1)

    # Los índices empiezan en 1. La columna 0 inicia cada camino aumentante.
    for fila in range(1, cantidad + 1):
        fila_asignada[0] = fila
        anterior = [0] * (cantidad + 1)
        distancia = [float("inf")] * (cantidad + 1)
        visitada = [False] * (cantidad + 1)
        columna = 0

        while True:
            visitada[columna] = True
            fila_actual = fila_asignada[columna]
            siguiente = 0
            delta = float("inf")
            for opcion in range(1, cantidad + 1):
                if visitada[opcion]:
                    continue
                reducido = (costes[fila_actual - 1][opcion - 1]
                            - potencial_fila[fila_actual] - potencial_columna[opcion])
                if reducido < distancia[opcion]:
                    distancia[opcion] = reducido
                    anterior[opcion] = columna
                if distancia[opcion] < delta:
                    siguiente, delta = opcion, distancia[opcion]

            # Ajusta los potenciales hasta alcanzar otra columna del camino.
            for opcion in range(cantidad + 1):
                if visitada[opcion]:
                    potencial_fila[fila_asignada[opcion]] += delta
                    potencial_columna[opcion] -= delta
                else:
                    distancia[opcion] -= delta
            columna = siguiente
            if fila_asignada[columna] == 0:
                break

        # Recorre el camino al revés para asignar la fila a una columna libre.
        while columna:
            previa = anterior[columna]
            fila_asignada[columna] = fila_asignada[previa]
            columna = previa

    columnas = [0] * cantidad
    for columna in range(1, cantidad + 1):
        columnas[fila_asignada[columna] - 1] = columna - 1
    return columnas


def emparejar(candidato: Cromosoma, referencia: Cromosoma,
              escenario: Escenario) -> tuple[float, list[Camara]]:
    """Devuelve r² y las cámaras de referencia alineadas al candidato."""
    origenes = sorted(enumerate(candidato), key=lambda elemento: elemento[1])
    destinos = sorted(referencia)
    diagonal2 = max(1, (escenario.ancho - 1) ** 2 + (escenario.alto - 1) ** 2)
    costes = [
        [((x - u) ** 2 + (y - v) ** 2) / diagonal2
         + 0.5 * (delta_angular(angulo, giro) / 180) ** 2
         for u, v, giro in destinos]
        for _, (x, y, angulo) in origenes
    ]
    columnas = _asignacion_minima(costes)
    alineadas = referencia.copy()
    for fila, columna in enumerate(columnas):
        alineadas[origenes[fila][0]] = destinos[columna]
    distancia2 = sum(costes[fila][columna] for fila, columna in enumerate(columnas))
    return distancia2 / len(candidato), alineadas


def atraccion(distancia2: float, parametros: ParametrosLuciernagas) -> float:
    return parametros.beta_0 * exp(-parametros.gamma * distancia2)


def reparar_propuesta(propuesta: Cromosoma, escenario: Escenario) -> Cromosoma:
    # Reserva primero las posiciones válidas y después corrige las conflictivas.
    reparada = propuesta.copy()
    ocupadas = set()
    pendientes = []
    for indice, (x, y, _) in enumerate(propuesta):
        posicion = (x, y)
        if posicion in escenario.conjunto_libre and posicion not in ocupadas:
            ocupadas.add(posicion)
        else:
            pendientes.append(indice)

    for indice in pendientes:
        x, y, angulo = propuesta[indice]
        posicion = min(
            (celda for celda in escenario.libres if celda not in ocupadas),
            key=lambda celda: (x - celda[0]) ** 2 + (y - celda[1]) ** 2,
        )
        ocupadas.add(posicion)
        reparada[indice] = (*posicion, angulo)
    return reparada


def mover(candidato: Cromosoma, referencia_alineada: list[Camara],
          beta: float, parametros: ParametrosLuciernagas,
          escenario: Escenario, azar: Random) -> Cromosoma:
    """Aplica atracción y ruido en cada pose, luego discretiza y repara."""
    propuesta = []
    alfa = parametros.alfa
    for (x, y, angulo), (u, v, giro) in zip(candidato, referencia_alineada):
        nuevo_x = x + beta * (u - x) + azar.uniform(-alfa, alfa)
        nuevo_y = y + beta * (v - y) + azar.uniform(-alfa, alfa)
        nueva_orientacion = (angulo + beta * delta_angular(angulo, giro)) / 45
        nueva_orientacion += azar.uniform(-alfa, alfa)
        propuesta.append((
            min(escenario.ancho - 1, max(0, round(nuevo_x))),
            min(escenario.alto - 1, max(0, round(nuevo_y))),
            (round(nueva_orientacion) % 8) * 45,
        ))
    return reparar_propuesta(propuesta, escenario)
