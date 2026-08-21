# Pipeline de refinamiento de FineWeb-Edu en español

## 1. Objetivo

Este proyecto refina documentos en español de **FineWeb-Edu** utilizando
un modelo desplegado en Azure OpenAI.

El objetivo no es traducir nuevamente los documentos, sino mejorar su
calidad textual:

-   corregir gramática, ortografía y puntuación;
-   mejorar claridad, cohesión y fluidez;
-   reorganizar frases cuando sea necesario;
-   conservar la información original;
-   evitar acortar el contenido;
-   evitar agregar información que no esté respaldada por el documento;
-   conservar el formato básico del texto.

Actualmente se soportan dos corpus:

-   `TokenHaven/FineWeb-Edu-Spanish`
-   `Helsinki-NLP/fineweb-edu-translated`, subset `spa`

------------------------------------------------------------------------

## 2. Flujo general

El pipeline trabaja documento por documento.

Cada documento recibe un `source_index`, que representa su posición
dentro del corpus leído por Hugging Face. Este índice se utiliza para
identificar el documento, controlar el progreso y evitar procesarlo
nuevamente cuando ya terminó correctamente.

El flujo general es:

1.  Seleccionar el corpus.
2.  Leer los documentos mediante Hugging Face `datasets`.
3.  Asignar `source_dataset` y `source_index`.
4.  Consultar el estado del documento.
5.  Saltar documentos ya procesados correctamente.
6.  Obtener el texto original.
7.  Contar sus tokens.
8.  Dividirlo en chunks si supera el máximo permitido.
9.  Refinar cada chunk con Azure OpenAI.
10. Validar la respuesta.
11. Reintentar cuando corresponda.
12. Unir los chunks refinados.
13. Construir el registro final.
14. Guardarlo en el shard correspondiente.
15. Actualizar el estado del documento.
16. Continuar con el siguiente documento.

------------------------------------------------------------------------

## 3. Lectura de los corpus

Los datasets se cargan utilizando `datasets.load_dataset()`.

Ejemplo:

``` bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset tokenhaven \
  --limit 100
```

`--dataset` indica qué corpus procesar.

Valores soportados:

``` text
tokenhaven
helsinki
```

`--limit` indica cuántos documentos se intentarán procesar en esa
ejecución.

Por ejemplo:

``` bash
--limit 100
```

significa que la ejecución trabajará con hasta 100 documentos
pendientes.

El límite no representa el número máximo total que puede tener el
corpus.

------------------------------------------------------------------------

## 4. `source_index`

Cada documento recibe un índice:

``` json
{
  "source_index": 0
}
```

Luego:

``` text
Documento 1 -> source_index = 0
Documento 2 -> source_index = 1
Documento 3 -> source_index = 2
...
```

Este valor permite relacionar el resultado refinado con la posición del
documento en el corpus de origen.

También es fundamental para el sistema de reanudación.

------------------------------------------------------------------------

## 5. Control de estado

El pipeline utiliza:

``` text
state.sqlite3
```

para registrar el estado de procesamiento.

La base permite saber qué documentos:

-   ya terminaron correctamente;
-   tuvieron errores;
-   quedaron pendientes.

Gracias a esto, una ejecución posterior puede continuar sin volver a
enviar innecesariamente al modelo los documentos que ya fueron
procesados correctamente.

Ejemplo:

``` text
Primera ejecución:
0 -> refined
1 -> refined
2 -> refined
3 -> error
4 -> refined
...
9 -> refined
```

En una ejecución posterior, los documentos terminados correctamente
pueden saltarse y el pipeline puede volver a trabajar sobre los que
correspondan según la lógica de estado.

------------------------------------------------------------------------

## 6. Obtención del texto

El texto que se refina proviene del campo principal del registro:

``` python
record.get("text")
```

En el archivo final se conserva como:

``` json
"text_original": "..."
```

La respuesta producida por el modelo se guarda como:

``` json
"text_refined": "..."
```

No se guarda una segunda copia denominada `text_input`, porque
actualmente el texto de entrada corresponde al texto original y esa
copia sería redundante.

------------------------------------------------------------------------

## 7. Conteo de tokens

Antes de enviar un documento al modelo se calcula su cantidad de tokens.

La configuración actual utiliza:

``` python
DEFAULT_MAX_INPUT_TOKENS = 45_000
```

Esto significa que un chunk puede contener como máximo aproximadamente
45.000 tokens.

Si un documento tiene menos de ese límite:

``` text
Documento: 2.000 tokens
        |
        v
1 chunk
```

Si supera el límite:

``` text
Documento: 100.000 tokens
        |
        v
Chunk 0 <= 45.000
Chunk 1 <= 45.000
Chunk 2 = resto
```

------------------------------------------------------------------------

## 8. División en chunks

Los documentos largos no se truncan.

En lugar de eliminar contenido, se dividen en varios chunks.

El algoritmo intenta encontrar un corte natural cerca del límite,
priorizando:

1.  separación entre párrafos;
2.  salto de línea;
3.  final de oración con `.`;
4.  final de pregunta con `?`;
5.  final de exclamación con `!`.

Esto reduce la posibilidad de cortar una oración o una palabra en un
lugar incorrecto.

Cada chunk se procesa independientemente y posteriormente las respuestas
se vuelven a unir.

------------------------------------------------------------------------

## 9. Refinamiento con Azure OpenAI

Cada chunk se envía al modelo configurado en Azure OpenAI.

El prompt solicita, entre otras cosas:

-   mantener el español;
-   mejorar gramática y redacción;
-   mejorar cohesión y fluidez;
-   conservar la información;
-   no inventar datos;
-   mantener citas y formato básico;
-   no devolver explicaciones adicionales.

La salida del modelo debe contener únicamente el texto refinado.

------------------------------------------------------------------------

## 10. Presupuesto de salida

El presupuesto máximo de generación se calcula dinámicamente según el
tamaño del chunk.

Las constantes principales son:

``` python
TARGET_MAX_LENGTH_RATIO = 1.4

COMPLETION_TOKEN_MARGIN = 256
MIN_COMPLETION_TOKENS = 512
MAX_COMPLETION_TOKENS = 64_000
```

`TARGET_MAX_LENGTH_RATIO = 1.4` establece un objetivo máximo equivalente
al 140 % de la longitud del texto de entrada.

El margen de 256 tokens evita colocar el límite de generación
exactamente en el tamaño esperado.

`MIN_COMPLETION_TOKENS` y `MAX_COMPLETION_TOKENS` establecen los límites
inferior y superior del presupuesto solicitado al modelo.

------------------------------------------------------------------------

## 11. Validación de longitud

Después de recibir una respuesta se compara su longitud con la entrada.

Se calcula:

``` text
length_ratio = longitud_refinada / longitud_entrada
```

Ejemplo:

``` text
Entrada:  10.000 caracteres
Salida:   10.300 caracteres

length_ratio = 1.03
```

Actualmente se busca que la salida no sea menor que la entrada y que
tampoco supere aproximadamente el 140 %.

Si la respuesta no cumple la validación de longitud, puede realizarse un
reintento específico.

``` python
LENGTH_RETRY_ATTEMPTS = 1
```

Esto significa:

``` text
Llamada inicial
      |
      v
Longitud inválida
      |
      v
1 reintento
```

Este retry es diferente de los reintentos provocados por errores
técnicos.

------------------------------------------------------------------------

## 12. Reintentos por errores técnicos

Los errores temporales de API utilizan otra política.

Configuración:

``` python
DEFAULT_MAX_RETRIES = 3
INITIAL_RETRY_DELAY_SECONDS = 2.0
RETRY_BACKOFF_FACTOR = 2.0
```

Ejemplo:

``` text
Llamada inicial
      |
    falla
      |
esperar 2 s
      |
Retry 1
      |
    falla
      |
esperar 4 s
      |
Retry 2
      |
    falla
      |
esperar 8 s
      |
Retry 3
```

Este mecanismo puede utilizarse ante errores temporales como límites de
solicitudes, problemas del servicio o timeouts, según la clasificación
implementada en el pipeline.

------------------------------------------------------------------------

## 13. Procesamiento de múltiples chunks

Supongamos que el documento con `source_index = 4` tiene 90.000 tokens.

Podría quedar:

``` text
Documento 4
   |
   +-- Chunk 0
   |
   +-- Chunk 1
   |
   +-- Chunk 2
```

Cada chunk se refina y valida por separado.

Si todos terminan correctamente:

``` text
Chunk 0 -> refined
Chunk 1 -> refined
Chunk 2 -> refined
              |
              v
     unir resultados
              |
              v
Documento 4 -> refined
```

La información de los chunks se conserva porque permite auditar qué
ocurrió con documentos largos.

------------------------------------------------------------------------

## 14. Registro final

Después de la limpieza de campos redundantes, el registro conserva
información del documento original, del refinamiento y del
procesamiento.

Ejemplo simplificado:

``` json
{
  "id": "<urn:uuid:...>",
  "source_dataset": "TokenHaven/FineWeb-Edu-Spanish",
  "source_index": 0,
  "language": "spa",
  "title": "...",
  "url": "https://...",
  "text_original": "...",
  "text_refined": "...",
  "metadata": {
    "dump": "...",
    "date": "...",
    "file_path": "...",
    "orig_text": "..."
  },
  "refinement_model": "gpt-5.4-mini",
  "original_length": 10057,
  "refined_length": 10232,
  "original_tokens": 2065,
  "refined_tokens": 2111,
  "chunk_count": 1,
  "chunks": [
    {
      "index": 0,
      "input_length": 10057,
      "input_tokens": 2065,
      "refined_length": 10232,
      "refined_tokens": 2111,
      "length_ratio": 1.0174,
      "finish_reason": "stop",
      "status": "refined",
      "retry_count": 0
    }
  ],
  "prompt_tokens": 2416,
  "completion_tokens": 2115,
  "total_tokens": 4531,
  "reasoning_tokens": 0,
  "finish_reason": "stop",
  "status": "refined",
  "error": null
}
```

### Campos redundantes eliminados

Ya no se guardan a nivel de documento:

``` text
text_input
input_length
input_tokens
was_chunked
```

También se evita duplicar la URL.

La URL normalizada queda:

``` json
"url": "https://..."
```

y se elimina `url` de la copia de `metadata`.

Importante: `metadata.orig_text` de TokenHaven no se elimina porque no
representa el mismo contenido que `text_original`.

En TokenHaven:

``` text
metadata.orig_text
    -> texto fuente original, por ejemplo en inglés

text_original
    -> versión española del corpus que recibe nuestro pipeline

text_refined
    -> versión española refinada por nuestro modelo
```

------------------------------------------------------------------------

## 15. Shards

Los resultados no tienen que almacenarse en un único JSONL gigantesco.

Se utilizan shards, es decir, archivos que contienen grupos de
resultados.

Ejemplo con:

``` python
DEFAULT_SHARD_SIZE = 10_000
```

``` text
part-000000.jsonl
part-000001.jsonl
part-000002.jsonl
...
```

Conceptualmente:

``` text
part-000000.jsonl -> primeros 10.000 índices
part-000001.jsonl -> siguientes 10.000
part-000002.jsonl -> siguientes 10.000
```

Esto facilita trabajar con corpus de millones de documentos y evita
depender de un único archivo enorme.

Para pruebas puede configurarse un tamaño pequeño, por ejemplo 10, para
verificar rápidamente la rotación de shards.

------------------------------------------------------------------------

## 16. Qué ocurre si falla un documento

Una falla en un documento no debería implicar perder todo el
procesamiento anterior.

Ejemplo:

``` text
0    -> refined
1    -> refined
...
9887 -> refined
9888 -> error
9889 -> refined
...
```

El estado del documento fallido queda registrado y el pipeline puede
continuar con los siguientes documentos según la lógica implementada.

Los documentos correctamente procesados permanecen guardados.

------------------------------------------------------------------------

## 17. Ejecuciones posteriores

Supongamos:

``` bash
--limit 10
```

y los primeros 10 documentos terminan correctamente.

En una ejecución posterior:

``` bash
--limit 20
```

el sistema consulta el estado y evita volver a procesar los documentos
ya completados, continuando con documentos pendientes hasta alcanzar el
trabajo solicitado por la ejecución.

El objetivo es que `--limit` controle cuánto trabajo realizar y no
obligue a comenzar siempre desde el índice cero.

------------------------------------------------------------------------

## 18. `--overwrite`

`--overwrite` debe utilizarse cuando se quiere comenzar nuevamente la
salida del dataset.

Ejemplo:

``` bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset tokenhaven \
  --limit 10 \
  --overwrite
```

Debe utilizarse con cuidado porque representa una nueva ejecución sobre
la salida existente, según la lógica implementada para reinicialización.

Para una ejecución normal que debe continuar el trabajo existente, no se
debe usar `--overwrite`.

------------------------------------------------------------------------

## 19. Prueba recomendada

Antes de procesar grandes cantidades de documentos:

``` bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset tokenhaven \
  --limit 10
```

Verificar:

-   que se creen los archivos esperados;
-   que `source_index` sea correcto;
-   que `text_original` esté completo;
-   que `text_refined` realmente sea diferente cuando corresponda;
-   que `status` sea `refined`;
-   que `error` sea `null`;
-   que los conteos sean razonables;
-   que los chunks se registren correctamente.

Luego aumentar progresivamente:

``` text
10
100
800
...
```

antes de comenzar una ejecución masiva.

------------------------------------------------------------------------

# Flujo completo

``` text
                         INICIO
                           |
                           v
                  Seleccionar dataset
                  TokenHaven / Helsinki
                           |
                           v
                  Hugging Face datasets
                           |
                           v
                  Leer siguiente registro
                           |
                           v
             Asignar source_dataset/index
                           |
                           v
                 Consultar state.sqlite3
                           |
                +----------+----------+
                |                     |
          Ya procesado             Pendiente
                |                     |
                v                     v
             Saltar            Obtener texto
                                      |
                                      v
                               Contar tokens
                                      |
                         +------------+------------+
                         |                         |
                    <= 45.000                 > 45.000
                         |                         |
                         v                         v
                      1 chunk              Dividir en chunks
                         |                         |
                         +------------+------------+
                                      |
                                      v
                             Enviar chunk a Azure
                                      |
                                      v
                            Recibir texto refinado
                                      |
                                      v
                           Validar longitud/salida
                                      |
                    +-----------------+-----------------+
                    |                                   |
                  válida                              inválida
                    |                                   |
                    |                          Retry de longitud
                    |                                   |
                    +-----------------+-----------------+
                                      |
                                      v
                         ¿Error técnico de la API?
                                      |
                         +------------+------------+
                         |                         |
                        No                        Sí
                         |                         |
                         |                 Reintentos con
                         |               exponential backoff
                         |                         |
                         +------------+------------+
                                      |
                                      v
                         Procesar todos los chunks
                                      |
                                      v
                           Unir textos refinados
                                      |
                                      v
                          Construir registro final
                                      |
                                      v
                     Guardar en part-XXXXXX.jsonl
                                      |
                                      v
                         Actualizar state.sqlite3
                                      |
                                      v
                          ¿Quedan documentos?
                             |              |
                            Sí             No
                             |              |
                             +--> repetir   v
                                         FIN
```

------------------------------------------------------------------------

## Resumen

El diseño busca cumplir cuatro objetivos principales:

1.  **No perder contenido:** los documentos largos se dividen en chunks
    en lugar de truncarse.
2.  **No repetir trabajo:** el estado permite identificar documentos ya
    procesados.
3.  **Tolerar fallos:** los errores de un documento o una llamada no
    deberían destruir el progreso anterior.
4.  **Escalar:** shards y procesamiento incremental permiten trabajar
    progresivamente con corpus de millones de documentos.
