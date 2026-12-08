# Algoritmo-Hibrido-Genetico-Luciernagas
Implementación en Python de un algoritmo híbrido que combina el algoritmo genético (AG) y el algoritmo de luciérnagas (FA) para optimizar la ubicación y orientación de cámaras de videovigilancia, buscando maximizar la cobertura del área.

OPTIMIZACIÓN HÍBRIDA DE CÁMARAS (AG + FA)

Desde esta carpeta, con Python 3.10 o posterior y Tkinter:

    python -m pip install -r requirements.txt
    python main.py

Usa el mismo intérprete en los dos comandos y al ejecutar desde VS Code.
Si el editor marca una importación como ausente, selecciona con
«Python: Select Interpreter» la instalación donde cargaste las dependencias.

Ajusta el escenario y marca paredes en el editor. Ejecuta el algoritmo
para ver los mapas inicial y final, y la evolución por generación.
En «Intervención del algoritmo de luciérnagas» elige una generación y
un individuo para consultar la propuesta y saber qué solución se conservó.
Los números de individuo corresponden a posiciones de la población
después del AG y se interpretan dentro de su generación.
