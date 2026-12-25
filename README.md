# cneurals

Xarxa neuronal *feedforward* escrita en C i accelerada amb OpenACC, aplicada a la predicció de fallades de discs durs amb les dades de [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).

**Pregunta del projecte:** fins on arriba una xarxa feta des de zero en C comparada amb el gradient boosting, en un problema tabular real i molt desequilibrat?

És un projecte personal que uneix dos treballs universitaris:

- **El motor:** la xarxa en C amb OpenACC d'una pràctica de Computació d'Altes Prestacions (UAB), que classificava dígits escrits a mà.
- **Les dades i la referència:** l'anàlisi de Backblaze d'un treball d'Aprenentatge Computacional, amb les variables, les etiquetes i els models ja avaluats.

## Estat

El codi és, de moment, una còpia de la pràctica: **només entrena amb optdigits**. Tot el que fa referència a Backblaze està per fer (vegeu [Full de ruta](#full-de-ruta)).

## La idea

```
landmarks/*.parquet ──> exportador (Python) ──> binari float32 ──> xarxa (C + OpenACC)
                                                                        │
                       avaluació (Python) <── prediccions (binari) <────┘
```

- **Python llegeix el Parquet**, amb `pyarrow`: selecció de files, normalització, valors buits i etiquetes. El C només fa `fread` de matrius contigües, sense cap dependència nova.
- **El C entrena i prediu.** Les prediccions tornen a Python per avaluar-les amb les mateixes mètriques que els altres models.

### El problema

Cada fila és un disc en una data de referència (un dimecres), amb 44 variables numèriques (valors SMART, com han canviat els últims dies, edat, absències...) i dues de categòriques (fabricant i model).

La xarxa tindrà **tres sortides sigmoides**, una per franja de temps: 0-7, 7-30 i 30-60 dies. Cada una estima la probabilitat `h` de fallar dins de la franja si el disc hi arriba viu. La probabilitat acumulada surt de combinar-les, i així mai no baixa quan creix l'horitzó:

```
P(fallar en 60 dies) = 1 − (1 − h1)(1 − h2)(1 − h3)
```

### Referència a batre

Validació creuada de 3 grups separats per disc, amb les probabilitats acumulades de les franges:

| Model | Detecció a 7 dies | Detecció a 30 dies | Detecció a 60 dies | PR-AUC a 30 dies | ROC-AUC a 30 dies |
| --- | --- | --- | --- | --- | --- |
| Gradient boosting | 64,5 % | 54,6 % | 48,4 % | 0,167 | 0,910 |
| Random forest | 64,7 % | 54,5 % | 48,3 % | 0,144 | 0,913 |
| Regressió logística | 58,2 % | 49,2 % | 43,3 % | 0,126 | 0,894 |

*Detecció*: percentatge de fallades que cauen dins de l'1 % de discs amb més risc de cada data. És la mètrica principal. L'*accuracy* no serveix: a 30 dies falla aproximadament un disc de cada 900.

Superar la regressió logística ja seria un bon resultat; amb dades tabulars, el gradient boosting costa de batre.

## Full de ruta

### 1. Arreglar la base

Comprovació: optdigits ha de continuar donant uns 926-930 encerts de 946.

- [ ] `readImg` (`common/common.c`) escriu un byte fora del buffer (el `\0` final de `fscanf("%s")`) i barreja `img_dim_x` i `img_dim_y` com a amplada de fila.
- [ ] Les etiquetes es llegeixen sense comprovar que siguin dins del rang.
- [ ] `ranpat` és a la pila (`main.c`): amb milions de files la desborda. Passar-lo a `malloc`.
- [ ] La barreja (`rando()` al quadrat) només pot arribar a unes 32.000 posicions diferents. Fer un Fisher-Yates amb un generador millor.
- [ ] `fwd_rows` reserva memòria per a tot el conjunt de test alhora (`initialize/initialize.c`). Limitar-lo i predir per blocs; el bucle de `test_nn` ja ho permet.

### 2. Adaptar la xarxa

Els canvis de sortida s'han de fer a les dues versions del backward, amb i sense `FUSE_BP`.

- [ ] Gradient de sortida: ara és `(a-y)*a*(1-a)`, que no correspon a l'entropia creuada i gairebé s'anul·la quan la sortida és a prop de 0 o d'1. Ha de ser `(a-y)`.
- [ ] Entrenar el biaix de la capa de sortida, que ara no s'actualitza mai, i inicialitzar-lo segons la taxa de fallades.
- [ ] Màscara per a les etiquetes desconegudes, a la loss i al gradient. No s'han de posar a 0.
- [ ] Fer la mitjana dels gradients del batch en lloc de la suma, perquè `alpha` no depengui de `batch_size`. Obliga a reajustar `alpha` a optdigits.
- [ ] Entrades en `float`: ara el dataset es carrega com a `char`.

### 3. Dades

- [ ] Exportador de Parquet a binari, amb una capçalera (files, columnes, versió) que el C pugui validar.
- [ ] Transformació `sign(x)·log1p(|x|)` dels SMART, normalització i indicadors de valor buit. **La mitjana i la desviació es calculen només amb els discs d'entrenament.**
- [ ] Codificació de fabricant i model.
- [ ] Lector binari en C.

### 4. Entrenar i comparar

- [ ] Prova petita amb un sol grup de validació i poques dates.
- [ ] Batch de 1.000 a 4.000 patrons: amb una xarxa petita i un batch de 50 dominaria el cost de llançar kernels.
- [ ] Desar prediccions i calcular detecció, PR-AUC i ROC-AUC contra la taula de dalt.
- [ ] Mesurar temps: CPU contra GPU.

Possibles ampliacions: Adam o *momentum*, *weight decay*, *early stopping* i *embeddings* per al model de disc.

## Regles d'avaluació

Són les del treball original. Si no es respecten, els resultats no són comparables.

- **Separació per disc:** un mateix disc mai no pot ser a entrenament i a validació. Els grups es calculen amb `crc32("fold:" + serial_number) % 3`.
- **Mostra d'entrenament:** totes les files positives i totes les dates del 15 % dels discs negatius. Mai no s'han de treure dates només als negatius, perquè la data delataria l'etiqueta.
- **Correcció de probabilitats** per la mostra de negatius: `p = q·π / (q·π + 1 − q)`, amb `π ≈ 0,15`.
- **Validació sencera:** s'avalua sobre totes les files amb etiqueta coneguda, sense mostrejar.
- **Tall d'etiquetes:** el desenvolupament no fa servir res posterior al 16-11-2025.
- **Test:** el període de 2026 ja es va fer servir al treball original. Tot es decideix amb validació creuada i el test es mira un sol cop, al final.

**Límit conegut:** Backblaze retira discs mirant, en part, els comptadors SMART 5, 187, 188, 197 i 198, que també són variables del model. Una part del que s'aprèn és aquesta regla, no anticipació real.

## Compilar i executar

```bash
SRC="main.c common/common.c configuration/config.c layer/layer.c randomizer/randomizer.c initialize/initialize.c training/training.c"
```

**CPU** (Linux, WSL o MSYS2; GCC ignora les directives OpenACC). Triga uns 40 s:

```bash
gcc -O3 -march=native $SRC -o cneurals -lm
./cneurals configuration/configfile.txt
```

**GPU NVIDIA**, amb `nvc` de l'[HPC SDK](https://developer.nvidia.com/hpc-sdk), a Linux:

```bash
nvc -Ofast -gpu=fastmath -acc=gpu -DFWD_VL=64 -DUSE_ASYNC -DFUSE_BP -DFUSE_UPD -DFUSE_LOSS $SRC -o cneurals -lm
```

A la pràctica, l'entrenament i el test d'optdigits trigaven uns 0,1 s en una GPU de l'aula.

- **Windows:** no hi ha versió nativa actual de l'HPC SDK; cal fer servir WSL2. Encara no s'ha provat.
- **GPU Pascal (sèrie GTX 10):** CUDA 13 ja no les suporta. Cal un HPC SDK amb CUDA 12.x i afegir `-gpu=cc60` o `cc61`, segons el model.

## Estructura

| Directori | Contingut |
| --- | --- |
| `main.c` | Entrenament, test i gestió de dades a la GPU |
| `training/` | Forward, backward, loss i actualització de pesos (kernels OpenACC) |
| `initialize/`, `layer/` | Creació de la xarxa i dels pesos |
| `common/` | Lectura del dataset i mesura de temps |
| `configuration/` | Lector i fitxer de configuració; l'ordre de les línies importa |
| `randomizer/` | Nombres aleatoris |
| `datasets/` | optdigits, com a prova de regressió. Les dades de Backblaze no es versionen |

## Crèdits

- **Codi base:** material docent de Computació d'Altes Prestacions, Escola d'Enginyeria, UAB. Els autors consten a la capçalera de cada fitxer.
- **Versió OpenACC i anàlisi de Backblaze:** treballs fets en equip amb companys de la UAB.
- **Dades:** [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) i [optdigits (UCI)](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).

El repositori encara no té llicència: abans de publicar-lo cal aclarir les condicions del codi base.
