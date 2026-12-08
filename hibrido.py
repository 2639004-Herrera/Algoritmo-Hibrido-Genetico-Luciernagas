"""Coordina el AG y el refinamiento de luciérnagas sobre una única población."""

from dataclasses import dataclass
from random import Random

from algoritmo_genetico import (
    Camara, Celda, Cromosoma, Escenario, ModeloCobertura, ParametrosGeneticos,
    cruzar, generar_poblacion, mutar, seleccionar_por_torneo,
)
from luciernagas import ParametrosLuciernagas, atraccion, emparejar, mover


Evaluado = tuple[float, Cromosoma]
CANDIDATOS_FA = 5


@dataclass(frozen=True)
class Intervencion:
    individuo: int
    antes: tuple[Camara, ...]
    propuesta: tuple[Camara, ...]
    cobertura_antes: float
    cobertura_propuesta: float
    referencia: int | None
    aceptada: bool
    nuevo_maximo: bool


@dataclass(frozen=True)
class RegistroGeneracion:
    numero: int
    intervenciones: tuple[Intervencion, ...]

    @property
    def aceptadas(self) -> int:
        return sum(intervencion.aceptada for intervencion in self.intervenciones)


@dataclass
class ResultadoHibrido:
    inicial: Cromosoma
    final: Cromosoma
    cubiertas_inicial: frozenset[Celda]
    cubiertas_final: frozenset[Celda]
    historial: list[float]
    generaciones_fa: list[RegistroGeneracion]
    escenario: Escenario
    alcance: float
    angulo_vision: float

    @property
    def total_aceptadas(self) -> int:
        return sum(generacion.aceptadas for generacion in self.generaciones_fa)


def generar_con_ag(evaluados: list[Evaluado], modelo: ModeloCobertura,
                   parametros: ParametrosGeneticos, azar: Random) -> list[Evaluado]:
    ordenados = sorted(evaluados, key=lambda evaluado: evaluado[0], reverse=True)
    siguiente = ordenados[:parametros.elite]
    while len(siguiente) < parametros.poblacion:
        padre_a = seleccionar_por_torneo(ordenados, parametros.torneo, azar)
        padre_b = seleccionar_por_torneo(ordenados, parametros.torneo, azar)
        hijo = padre_a
        if azar.random() < parametros.prob_cruza:
            hijo = cruzar(padre_a, padre_b, modelo.escenario, azar)
        hijo = mutar(hijo, modelo.escenario, parametros.prob_mutacion, azar)
        siguiente.append((modelo.porcentaje(hijo), hijo))
    return siguiente


def buscar_referencia(candidato: Evaluado, poblacion: tuple[Evaluado, ...],
                      escenario: Escenario) -> tuple[int, float, list[Camara]] | None:
    """Entre los mejores en cobertura que el candidato, elige el más atractivo."""
    cobertura, camaras = candidato
    mejor = None
    mejor_clave = None
    for indice, (fitness, referencia) in enumerate(poblacion):
        if fitness <= cobertura:
            continue
        distancia2, alineadas = emparejar(camaras, referencia, escenario)
        # Con gamma positivo, la menor distancia equivale a mayor atracción.
        clave = (distancia2, -fitness, indice)
        if mejor_clave is None or clave < mejor_clave:
            mejor_clave = clave
            mejor = (indice + 1, distancia2, alineadas)
    return mejor


def refinar_con_fa(poblacion_ag: list[Evaluado], modelo: ModeloCobertura,
                   elite: int, parametros: ParametrosLuciernagas, azar: Random
                   ) -> tuple[list[Evaluado], tuple[Intervencion, ...]]:
    # Se fijan candidatos y referencias sobre la misma población posterior al AG.
    base = tuple(poblacion_ag)
    candidatos = sorted(range(elite, len(base)), key=lambda indice: (base[indice][0], indice))
    refinada = list(base)
    intervenciones = []
    mejor_vigente = max(fitness for fitness, _ in base)

    for indice in candidatos[:CANDIDATOS_FA]:
        cobertura, anterior = base[indice]
        referencia = buscar_referencia(base[indice], base, modelo.escenario)
        if referencia is None:
            misma = tuple(anterior)
            intervenciones.append(Intervencion(indice + 1, misma, misma, cobertura,
                                               cobertura, None, False, False))
            continue

        posicion_ref, distancia2, alineadas = referencia
        propuesta = mover(anterior, alineadas, atraccion(distancia2, parametros),
                         parametros, modelo.escenario, azar)
        # El modelo de cobertura valida también ocupación y orientaciones.
        fitness = modelo.porcentaje(propuesta)
        aceptada = fitness > cobertura
        nuevo_maximo = aceptada and fitness > mejor_vigente
        if aceptada:
            refinada[indice] = (fitness, propuesta)
        if nuevo_maximo:
            mejor_vigente = fitness
        intervenciones.append(Intervencion(
            indice + 1, tuple(anterior), tuple(propuesta), cobertura, fitness,
            posicion_ref, aceptada, nuevo_maximo,
        ))
    return refinada, tuple(intervenciones)


def optimizar_hibrido(
    escenario: Escenario, cantidad_camaras: int = 3, alcance: float = 5,
    angulo_vision: float = 90, parametros: ParametrosGeneticos = ParametrosGeneticos(),
    parametros_fa: ParametrosLuciernagas = ParametrosLuciernagas(),
) -> ResultadoHibrido:
    if parametros.poblacion - parametros.elite < CANDIDATOS_FA:
        raise ValueError("El híbrido necesita al menos cinco individuos fuera de la élite.")
    azar = Random(parametros.semilla)
    modelo = ModeloCobertura(escenario, alcance, angulo_vision)
    poblacion = generar_poblacion(escenario, cantidad_camaras, parametros.poblacion, azar)
    evaluados = [(modelo.porcentaje(camaras), camaras) for camaras in poblacion]
    cobertura, inicial = max(evaluados, key=lambda evaluado: evaluado[0])
    final = inicial
    historial = [cobertura]
    generaciones_fa = []

    for numero in range(1, parametros.generaciones + 1):
        poblacion_ag = generar_con_ag(evaluados, modelo, parametros, azar)
        evaluados, intervenciones = refinar_con_fa(
            poblacion_ag, modelo, parametros.elite, parametros_fa, azar,
        )
        cobertura, final = max(evaluados, key=lambda evaluado: evaluado[0])
        historial.append(cobertura)
        generaciones_fa.append(RegistroGeneracion(numero, intervenciones))

    return ResultadoHibrido(
        inicial, final, modelo.celdas_cubiertas(inicial), modelo.celdas_cubiertas(final),
        historial, generaciones_fa, escenario, alcance, angulo_vision,
    )
