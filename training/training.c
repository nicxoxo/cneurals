/*
 *  training.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona
 *  Created on: 31 gen. 2019
 *  Last modified: fall 24 (curs 24-25)
 *  Author: ecesar, asikora
 *  Modified: Blanca Llauradó, Christian Germer
 *
 *  Descripció:
 *  Funcions per entrenar la xarxa neuronal.
 *
 *  Versió OpenACC 2 (per batch):
 *  Els pesos no canvien dins d'un batch, així que els B patrons del batch es
 *  processen alhora. Les activacions de cada capa passen a ser matrius
 *  [B x n] (índex [b*n + j]) i els productes matriu-vector de la versió 1
 *  passen a ser productes matriu-matriu. Cada kernel fa B vegades més feina
 *  i se'n llancen B vegades menys: el coll d'ampolla de la versió 1 era el
 *  cost de llançar i sincronitzar uns 330.000 kernels petits.
 *
 *  L'algorisme no canvia: els gradients ja s'acumulaven sobre tot el batch
 *  abans d'update_weights. Només canvia l'ordre d'algunes sumes.
 *
 *  Com a la versió 1, totes les dades són a la GPU des de main.c (enter
 *  data), tots els kernels porten present(...) i s'hi accedeix amb punters
 *  locals.
 */

#include "training.h"

#include <math.h>
#include <stdio.h>

/*
 * Experiment gang/vector (es tria en compilar amb -D; sense cap opció, el
 * compilador decideix com a la V2 base):
 *   -DFWD_VL=<n>       forward: vector_length(n)
 *   -DFWD_GANGS=<g>    forward: num_gangs(g), amb vector_length(FWD_VL)
 *                      (128 si no s'indica)
 *   -DFWD_TILE=<a>,<b> forward: tile(a, b) sobre (b, j) en lloc de
 *                      collapse(2); la suma sobre k passa a seq (els fils
 *                      vector ja es fan servir per al tile)
 *   -DDW_SWAP          dw: collapse sobre (k, j) en lloc de (j, k)
 * Les directives OpenACC fan substitució de macros, així que els valors es
 * poden passar directament a les clàusules.
 */
#if defined(FWD_GANGS) && !defined(FWD_VL)
#define FWD_VL 128
#endif

/*
 * Fusió de kernels (branca OpenACC-V2.F; es tria en compilar amb -D):
 *   -DFUSE_BP    backward: un sol kernel per capa en lloc de quatre
 *   -DFUSE_UPD   update_weights: un sol kernel per a tota la xarxa
 *   -DFUSE_LOSS  loss dins del kernel del backward de la capa de sortida
 *                (requereix FUSE_BP)
 *
 * Restricció que condiciona tot el disseny: dins d'una regió parallel,
 * OpenACC no sincronitza els gangs entre dos "loop". Un gang pot començar
 * el segon bucle mentre un altre encara és al primer. Per tant, només es
 * poden fusionar bucles que no llegeixin res que un altre bucle de la
 * mateixa regió escrigui. Això descarta fusionar el forward (cada capa llegeix
 * l'anterior) i obliga a no guardar dz al backward (vegeu
 * back_prop_layer_batch).
 */
#if defined(FUSE_LOSS) && !defined(FUSE_BP)
#error "FUSE_LOSS requereix FUSE_BP"
#endif
// Fils per gang de les regions fusionades (128, com tria el compilador als
// kernels separats); es pot canviar amb -DFUSE_VL=<n>
#ifndef FUSE_VL
#define FUSE_VL 128
#endif
// Fils per gang del gather del batch (-DFEED_VL=<n>)
#ifndef FEED_VL
#define FEED_VL 128
#endif

/*
 * Pas c del pla (fusionar les 4 capes del forward en una regió): no
 * s'implementa. Cada capa llegeix les activacions que escriu l'anterior, i
 * dins d'una regió no hi ha barrera entre gangs: seria una condició de
 * carrera. Només es podria fer amb un sol gang, que deixaria la capa
 * 1024 -> 500 en un sol multiprocessador.
 */

// Datasets en arrays contigus (vegeu flatten_patterns a main.c).
// X[p*num_neurons[0] + j]: imatge p.  Y[p*num_out + j]: sortida desitjada p.
xin_t* X = NULL;
float* Y = NULL;
// Sortides desitjades del batch actual, [B x num_out] (les omple
// feed_input_batch). Els kernels del batch només indexen Yb, mai Y.
float* Yb = NULL;
// FUSE_LOSS: loss de cada patró de l'epoch, en l'ordre de ranpat
// (num_training_patterns elements); se sumen al final de l'epoch.
float* Lp = NULL;

/**
 * @brief Carrega el batch a la capa d'entrada (i les seves sortides
 * desitjades a Yb), recollint els patrons en l'ordre de ranpat.
 *
 * @details ranpat és a la GPU (s'hi envia un cop per epoch), així que el
 * gather es fa GPU -> GPU en un sol kernel: un fil per element de
 * actv0[b][j] i un per element de Yb[b][j]. Les dues bucles van dins d'una
 * mateixa regió parallel, per tant és un sol llançament.
 *
 * @param ranpat Ordre dels patrons de l'epoch, present a la GPU.
 * @param start Posició del primer patró del batch dins de ranpat.
 * @param B Patrons del batch.
 **/
void feed_input_batch(const int* ranpat, int start, int B) {
    int n_in = num_neurons[0], n_out = num_neurons[num_layers - 1];
    int np = num_training_patterns;
    float* actv = lay[0].actv;
    const xin_t* x = X;
    const float* y = Y;
    float* yb = Yb;
    // La regió té dos bucles i es llança amb un sol nombre de gangs: es
    // dimensiona per al bucle gran (B*n_in) perquè el compilador no la
    // dimensioni pel petit (B*n_out), com passava a les regions fusionades.
    int gangs = (B * n_in + FEED_VL - 1) / FEED_VL;

    #pragma acc parallel ACC_ASYNC num_gangs(gangs) vector_length(FEED_VL) \
        present(actv[0:B*n_in], x[0:np*n_in], y[0:np*n_out], \
                yb[0:B*n_out], ranpat[0:np])
    {
        #pragma acc loop gang vector collapse(2)
        for (int b = 0; b < B; b++)
            for (int j = 0; j < n_in; j++)
                actv[b * n_in + j] = x[(size_t)ranpat[start + b] * n_in + j];

        #pragma acc loop gang vector collapse(2)
        for (int b = 0; b < B; b++)
            for (int j = 0; j < n_out; j++)
                yb[b * n_out + j] = y[(size_t)ranpat[start + b] * n_out + j];
    }
}

/**
 * @brief Carrega B patrons consecutius d'un conjunt (el de test) a la capa
 * d'entrada, a partir del patró start. Sense gather ni sortides desitjades.
 **/
void feed_input_rows(const xin_t* set, int start, int B) {
    int n_in = num_neurons[0];
    float* actv = lay[0].actv;
    const xin_t* img = set + (size_t)start * n_in;

    #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
        present(actv[0:B*n_in], img[0:B*n_in])
    for (int b = 0; b < B; b++)
        for (int j = 0; j < n_in; j++)
            actv[b * n_in + j] = img[b * n_in + j];
}

/**
 * @brief Propagació endavant dels B patrons de la capa d'entrada.
 *
 * @details Per a cada capa (seqüencial, cada capa necessita l'anterior):
 *     Z = A_prev · Wᵀ + bias,  A = RELU(Z) o Sigmoid(Z) a la sortida.
 * Cada parell (patró b, neurona j) és independent i va a un gang
 * (collapse(2)); el producte escalar sobre k es reparteix entre els fils
 * vector del gang amb una reducció, amb accessos consecutius en k tant a w
 * com a actv_prev. Un llançament per capa i batch (4) en lloc d'un per capa
 * i patró (200).
 *
 * @param B Patrons a propagar (files de les matrius d'activació).
 */
void forward_prop_batch(int B) {
    for (int i = 1; i < num_layers; i++) {
        int n = num_neurons[i], n_prev = num_neurons[i - 1];
        int sortida = (i == num_layers - 1);
        float* w = lay[i - 1].out_weights;
        float* actv_prev = lay[i - 1].actv;
        float* bias = lay[i].bias;
        float* z = lay[i].z;
        float* actv = lay[i].actv;

#define FWD_PRESENT present(w[0:n*n_prev], actv_prev[0:B*n_prev], bias[0:n], \
                            z[0:B*n], actv[0:B*n])
#if defined(FWD_TILE)
        #pragma acc parallel loop ACC_ASYNC tile(FWD_TILE) FWD_PRESENT
#elif defined(FWD_GANGS)
        #pragma acc parallel loop ACC_ASYNC gang collapse(2) num_gangs(FWD_GANGS) \
            vector_length(FWD_VL) FWD_PRESENT
#elif defined(FWD_VL)
        #pragma acc parallel loop ACC_ASYNC gang collapse(2) vector_length(FWD_VL) FWD_PRESENT
#else
        #pragma acc parallel loop ACC_ASYNC gang collapse(2) FWD_PRESENT
#endif
        for (int b = 0; b < B; b++)
            for (int j = 0; j < n; j++) {
                float s = bias[j];
#if defined(FWD_TILE)
                #pragma acc loop seq
#else
                #pragma acc loop vector reduction(+:s)
#endif
                for (int k = 0; k < n_prev; k++)
                    s += w[j * n_prev + k] * actv_prev[b * n_prev + k];
                z[b * n + j] = s;
                if (!sortida)  // Relu Activation Function for Hidden Layers
                    actv[b * n + j] = (s < 0) ? 0 : s;
                else           // Sigmoid Activation Function for Output Layer
                    actv[b * n + j] = 1 / (1 + exp(-s));
            }

        if (debug == 1) {
            // Només en depuració: baixa el primer patró per imprimir-lo
            // (abans cal que la cua hagi acabat el kernel d'aquesta capa)
#ifdef USE_ASYNC
            #pragma acc wait(1)
#endif
            #pragma acc update host(actv[0:n], z[0:n])
            printf("Valors activació capa %d (patró 0 del batch)\n", i);
            for (int j = 0; j < n; j++)
                printf("%f %f ", actv[j], z[j]);
            printf("\n\n");
        }
    }
}

/**
 * @brief Calcula la funció de pèrdua dels B patrons del batch i l'acumula
 * a *loss.
 *
 * @details Entropia Creuada Binària (Binary Cross-Entropy o Log Loss), com
 * a la versió seqüencial. Cada patró b la calcula un fil (10 sortides, en
 * double i arrodonida a float, com abans) i els B valors se sumen amb una
 * reducció.
 *
 * El resultat s'ha de sumar a *loss, que viu a la GPU i només es baixa un
 * cop per epoch. Una reducció normal tornaria el resultat a la CPU (una
 * sincronització per batch), i fer que cada fil sumés amb atomic a *loss
 * serialitzaria el kernel. Per això la regió fa servir un sol gang
 * (num_gangs(1)): la reducció es fa entre els fils vector del gang i la
 * suma final a *loss l'executa el gang un sol cop, tot en un llançament.
 * Amb B = 50 n'hi ha prou amb un gang.
 *
 * Diferència amb la seqüencial: la loss de l'epoch se suma en un altre
 * ordre (per batch, en arbre), així que pot variar en els últims decimals.
 * No afecta l'entrenament, només el valor impres.
 *
 * @param B Patrons del batch.
 * @param loss Acumulador de la loss de l'epoch, present a la GPU.
 */
void compute_loss_batch(int B, float* loss) {
    int n = num_neurons[num_layers - 1];
    float* actv = lay[num_layers - 1].actv;
    float* yb = Yb;

#if defined(LOSS_Q2)
    // Cua 2: espera el forward (cua 1) i s'executa en paral·lel amb el
    // backward, que només llegeix actv i yb. Abans del gather del batch
    // següent, la cua 1 espera la 2 (train_neural_net).
    #pragma acc parallel ACC_ASYNC2 num_gangs(1) vector_length(128) \
        present(actv[0:B*n], yb[0:B*n], loss[0:1])
#else
    #pragma acc parallel ACC_ASYNC num_gangs(1) vector_length(128) \
        present(actv[0:B*n], yb[0:B*n], loss[0:1])
#endif
    {
        float batch_loss = 0;
        #pragma acc loop vector reduction(+:batch_loss)
        for (int b = 0; b < B; b++) {
            double tmpcost = 0, p;
            for (int j = 0; j < n; j++) {
                float a = actv[b * n + j];
                float y = yb[b * n + j];
                p = a;
                if (a < EPSILON) p = EPSILON;
                else if (a > 1 - EPSILON) p = 1 - EPSILON;
                tmpcost += y * log(p) + (1 - y) * log(1.0 - p);
            }
            batch_loss += (float)(-tmpcost / n);
        }
        loss[0] += batch_loss;
    }
}

/**
 * @brief Calcula la contribució de la capa i al gradient per a tot el batch.
 *
 * @details Quatre kernels:
 *   1. dz[b][j]: a la sortida depèn de l'error (actv - y); a les capes
 *      ocultes, de la derivada de RELU. Un fil per (b, j).
 *   2. dbias[j] = sum_b dz[b][j]. Un fil per neurona j. Va en un kernel a
 *      part: si es fusionés amb el de dw (que fa collapse sobre j i k), tots
 *      els fils k d'una mateixa j escriurien dbias[j] alhora.
 *   3. dw[j][k] = sum_b dz[b][j] * actv_prev[b][k] (dw = dZᵀ · A_prev). Un
 *      fil per pes (collapse(2) sobre j i k); la suma sobre els B patrons
 *      la fa el mateix fil. S'escriu amb "=" (no "+="), així que ja no cal
 *      posar dw i dbias a zero abans de cada batch (init_deltas).
 *   4. dactv_prev[b][k] = sum_j w[j][k] * dz[b][j] (dA_prev = dZ · W), un
 *      fil per (b, k), cada fil escriu un sol element. No cal per a la capa
 *      d'entrada (i == 1).
 * Als kernels 2, 3 i 4 la suma es fa en el mateix ordre que la versió
 * seqüencial (b creixent, j creixent), de manera que els gradients
 * coincideixen amb els de la versió 1.
 */
#if defined(FUSE_BP)
/*
 * Versió fusionada (-DFUSE_BP): una sola regió parallel per capa amb tres
 * bucles independents, és a dir, un llançament en lloc de quatre.
 *
 * Els bucles de dbias, dw i dactv_prev llegeixen dz, i a la versió no
 * fusionada dz el calcula un kernel anterior. Dins d'una mateixa regió no
 * hi ha barrera entre gangs, així que un kernel que escrivís dz i els tres
 * bucles que el llegeixen tindria una condició de carrera. En lloc de
 * guardar dz, cada bucle el recalcula on el necessita (DZ): és una
 * operació elemental (una comparació a les capes ocultes, tres operacions
 * a la sortida), feta amb les mateixes dades i la mateixa expressió, i els
 * tres bucles queden independents entre ells:
 *   - llegeixen z, actv, dactv (capa i), yb, w i actv_prev, que no escriu
 *     cap bucle de la regió;
 *   - escriuen dbias, dw i dactv_prev (capa i-1), cadascun un array
 *     diferent i cada element un sol fil.
 * Amb FUSE_LOSS, la capa de sortida hi afegeix un quart bucle, també
 * independent, que guarda la loss de cada patró a Lp.
 */
#define DZ(b, j) (sortida                                                   \
    ? (actv[(b) * n + (j)] - yb[(b) * n + (j)]) * actv[(b) * n + (j)]      \
          * (1 - actv[(b) * n + (j)])                                      \
    : ((z[(b) * n + (j)] >= 0) ? dactv[(b) * n + (j)] : 0))

static void back_prop_layer_batch(int i, int B, int start) {
    int n = num_neurons[i], n_prev = num_neurons[i - 1];
    int n_out = num_neurons[num_layers - 1];
    int np = num_training_patterns;
    int sortida = (i == num_layers - 1);
    int enrere = (i > 1);  // dactv_prev no cal per a la capa d'entrada
    float* z = lay[i].z;
    float* actv = lay[i].actv;
    float* dactv = lay[i].dactv;
    float* dbias = lay[i].dbias;
    float* w = lay[i - 1].out_weights;
    float* dw = lay[i - 1].dw;
    float* actv_prev = lay[i - 1].actv;
    float* dactv_prev = lay[i - 1].dactv;
    float* yb = Yb;
#if defined(FUSE_LOSS)
    float* lp = Lp;
    int amb_loss = sortida;
#define LOSS_PRESENT present(lp[0:np])
#else
#define LOSS_PRESENT
#endif

    // Mida de la graella fixada explícitament. Una regió amb diversos bucles
    // es llança amb un sol nombre de gangs, i sense num_gangs el compilador
    // el pot triar a partir d'un bucle petit (dbias, dactv o la loss, de 50
    // iteracions), deixant el de dw (fins a 512.000 iteracions) amb molts
    // pocs fils. Es dimensiona per al bucle més llarg; als curts els sobren
    // fils, cosa molt més barata.
    int iters = n * n_prev;
    if (B * n_prev > iters) iters = B * n_prev;
    if (n > iters) iters = n;
    int gangs = (iters + FUSE_VL - 1) / FUSE_VL;

    #pragma acc parallel ACC_ASYNC num_gangs(gangs) vector_length(FUSE_VL) \
        present(z[0:B*n], actv[0:B*n], dactv[0:B*n], dbias[0:n], \
                w[0:n*n_prev], dw[0:n*n_prev], actv_prev[0:B*n_prev], \
                dactv_prev[0:B*n_prev], yb[0:B*n_out]) LOSS_PRESENT
    {
        // Gradient del biaix: dbias[j] = sum_b dz[b][j]
        #pragma acc loop gang vector
        for (int j = 0; j < n; j++) {
            float s = 0;
            #pragma acc loop seq
            for (int b = 0; b < B; b++)
                s += DZ(b, j);
            dbias[j] = s;
        }

        // Gradient dels pesos: dw[j][k] = sum_b dz[b][j] * actv_prev[b][k]
        #pragma acc loop gang vector collapse(2)
        for (int j = 0; j < n; j++)
            for (int k = 0; k < n_prev; k++) {
                float s = 0;
                #pragma acc loop seq
                for (int b = 0; b < B; b++)
                    s += DZ(b, j) * actv_prev[b * n_prev + k];
                dw[j * n_prev + k] = s;
            }

        // Error cap enrere: dactv_prev[b][k] = sum_j w[j][k] * dz[b][j]
        if (enrere) {
            #pragma acc loop gang vector collapse(2)
            for (int b = 0; b < B; b++)
                for (int k = 0; k < n_prev; k++) {
                    float s = 0;
                    #pragma acc loop seq
                    for (int j = 0; j < n; j++)
                        s += w[j * n_prev + k] * DZ(b, j);
                    dactv_prev[b * n_prev + k] = s;
                }
        }

#if defined(FUSE_LOSS)
        // Loss de cada patró (com compute_loss_batch, sense la suma): cada
        // fil escriu la del seu patró a Lp; loss_epoch_sum les suma.
        if (amb_loss) {
            #pragma acc loop gang vector
            for (int b = 0; b < B; b++) {
                double tmpcost = 0, p;
                for (int j = 0; j < n; j++) {
                    float a = actv[b * n + j];
                    float y = yb[b * n + j];
                    p = a;
                    if (a < EPSILON) p = EPSILON;
                    else if (a > 1 - EPSILON) p = 1 - EPSILON;
                    tmpcost += y * log(p) + (1 - y) * log(1.0 - p);
                }
                lp[start + b] = (float)(-tmpcost / n);
            }
        }
#endif
    }
}
#undef DZ
#undef LOSS_PRESENT

#else  // !FUSE_BP

static void back_prop_layer_batch(int i, int B, int start) {
    (void)start;
    int n = num_neurons[i], n_prev = num_neurons[i - 1];
    int sortida = (i == num_layers - 1);
    float* dz = lay[i].dz;
    float* z = lay[i].z;
    float* actv = lay[i].actv;
    float* dactv = lay[i].dactv;
    float* dbias = lay[i].dbias;
    float* w = lay[i - 1].out_weights;
    float* dw = lay[i - 1].dw;
    float* actv_prev = lay[i - 1].actv;
    float* dactv_prev = lay[i - 1].dactv;
    float* yb = Yb;

    // 1. dz
    if (sortida) {
        #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
            present(dz[0:B*n], actv[0:B*n], yb[0:B*n])
        for (int b = 0; b < B; b++)
            for (int j = 0; j < n; j++) {
                float a = actv[b * n + j];
                dz[b * n + j] = (a - yb[b * n + j]) * a * (1 - a);
            }
    } else {
        #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
            present(dz[0:B*n], z[0:B*n], dactv[0:B*n])
        for (int b = 0; b < B; b++)
            for (int j = 0; j < n; j++)
                dz[b * n + j] = (z[b * n + j] >= 0) ? dactv[b * n + j] : 0;
    }

#if defined(BP_Q2)
    // BP_Q2: dactv a la cua 2, encuat just després de dz perquè només
    // n'esperi el càlcul (wait(1)) i s'executi en paral·lel amb dbias i dw
    // (cua 1). Llegeix w, que ningú escriu fins a update_weights.
    // 4. Error cap enrere
    if (i > 1) {
        #pragma acc parallel loop ACC_ASYNC2 gang vector collapse(2) \
            present(dactv_prev[0:B*n_prev], w[0:n*n_prev], dz[0:B*n])
        for (int b = 0; b < B; b++)
            for (int k = 0; k < n_prev; k++) {
                float s = 0;
                #pragma acc loop seq
                for (int j = 0; j < n; j++)
                    s += w[j * n_prev + k] * dz[b * n + j];
                dactv_prev[b * n_prev + k] = s;
            }
    }
#endif

    // 2. Gradient del biaix
    #pragma acc parallel loop ACC_ASYNC gang vector present(dbias[0:n], dz[0:B*n])
    for (int j = 0; j < n; j++) {
        float s = 0;
        #pragma acc loop seq
        for (int b = 0; b < B; b++)
            s += dz[b * n + j];
        dbias[j] = s;
    }

    // 3. Gradient dels pesos
#if defined(DW_SWAP)
    // Variant: fils consecutius recorren j (lectures de dz consecutives,
    // escriptures de dw separades n_prev posicions)
    #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
        present(dw[0:n*n_prev], dz[0:B*n], actv_prev[0:B*n_prev])
    for (int k = 0; k < n_prev; k++)
        for (int j = 0; j < n; j++) {
#else
    // Fils consecutius recorren k (lectures d'actv_prev i escriptures de dw
    // consecutives)
    #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
        present(dw[0:n*n_prev], dz[0:B*n], actv_prev[0:B*n_prev])
    for (int j = 0; j < n; j++)
        for (int k = 0; k < n_prev; k++) {
#endif
            float s = 0;
            #pragma acc loop seq
            for (int b = 0; b < B; b++)
                s += dz[b * n + j] * actv_prev[b * n_prev + k];
            dw[j * n_prev + k] = s;
        }

#if !defined(BP_Q2)
    // 4. Error cap enrere
    if (i > 1) {
        #pragma acc parallel loop ACC_ASYNC gang vector collapse(2) \
            present(dactv_prev[0:B*n_prev], w[0:n*n_prev], dz[0:B*n])
        for (int b = 0; b < B; b++)
            for (int k = 0; k < n_prev; k++) {
                float s = 0;
                #pragma acc loop seq
                for (int j = 0; j < n; j++)
                    s += w[j * n_prev + k] * dz[b * n + j];
                dactv_prev[b * n_prev + k] = s;
            }
    }
#else
    // La capa següent (dz) llegeix dactv_prev: la cua 1 espera la 2
    #pragma acc wait(2) async(1)
#endif
}
#endif  // FUSE_BP

/**
 * @brief Calcula els gradients (dw, dbias) de tot el batch.
 *
 * @details Recorre les capes de la sortida cap a l'entrada; cada capa
 * necessita el dactv que deixa la següent, per tant aquest bucle és
 * seqüencial i la feina de cada capa es fa a la GPU.
 */
void back_prop_batch(int B, int start) {
    for (int i = num_layers - 1; i > 0; i--)
        back_prop_layer_batch(i, B, start);
}

#if defined(FUSE_LOSS)
/**
 * @brief Suma a *loss les losses dels count primers patrons de l'epoch
 * (Lp), un cop per epoch.
 *
 * @details Un sol fil, en l'ordre en què s'han entrenat els patrons: és el
 * mateix ordre de suma que la versió seqüencial (patró a patró, en float).
 * 1.900 sumes en un sol kernel per epoch, en lloc d'un kernel de loss per
 * batch.
 */
void loss_epoch_sum(int count, float* loss) {
    int np = num_training_patterns;
    float* lp = Lp;
    #pragma acc serial ACC_ASYNC present(lp[0:np], loss[0:1])
    {
        float s = loss[0];
        for (int p = 0; p < count; p++)
            s += lp[p];
        loss[0] = s;
    }
}
#endif

/**
 * @brief Actualitza els vectors de pesos (out_weights) i de biax (bias) de cada
 * etapa d'acord amb els càlculs fet a la funció de back_prop i el factor
 * d'aprenentatge alpha
 *
 * @details Tots els elements són independents: un fil per pes (collapse(2))
 * i un fil per biaix. Es manté el comportament original: el biaix de la capa
 * i s'actualitza amb el dbias de la capa i, per i < num_layers - 1 (el de la
 * capa de sortida no s'actualitza mai i el de la capa d'entrada, amb
 * dbias = 0).
 *
 * @see back_prop_batch
 */
void update_weights(void) {
    float a = alpha;
#if defined(FUSE_UPD)
    // Versió fusionada (-DFUSE_UPD): els paràmetres de totes les capes són
    // blocs contigus (W_all, B_all...), així que n'hi ha prou amb dos bucles
    // independents en una sola regió (un llançament en lloc de vuit). Els
    // n_B_upd primers biaixos són els de les capes 0..num_layers-2: el de la
    // capa de sortida continua sense actualitzar-se.
    float *W = W_all, *dW = dW_all, *Bv = B_all, *dBv = dB_all;
    int nw = (int)n_W, nbu = (int)n_B_upd;
    // Graella per al bucle llarg (els pesos), com al backward fusionat
    int gangs = (nw + FUSE_VL - 1) / FUSE_VL;

    #pragma acc parallel ACC_ASYNC num_gangs(gangs) vector_length(FUSE_VL) present(W[0:nw], dW[0:nw], Bv[0:nbu], dBv[0:nbu])
    {
        #pragma acc loop gang vector
        for (int t = 0; t < nw; t++)  // Update Weights
            W[t] = W[t] - (a * dW[t]);

        #pragma acc loop gang vector
        for (int t = 0; t < nbu; t++)  // Update Bias
            Bv[t] = Bv[t] - (a * dBv[t]);
    }
#else
    for (int i = 0; i < num_layers - 1; i++) {
        int n = num_neurons[i], m = num_neurons[i + 1];
        float* w = lay[i].out_weights;
        float* dw = lay[i].dw;
        float* bias = lay[i].bias;
        float* dbias = lay[i].dbias;

        #pragma acc parallel loop ACC_ASYNC collapse(2) present(w[0:n*m], dw[0:n*m])
        for (int j = 0; j < m; j++)
            for (int k = 0; k < n; k++)  // Update Weights
                w[j * n + k] = w[j * n + k] - (a * dw[j * n + k]);

        #pragma acc parallel loop ACC_ASYNC present(bias[0:n], dbias[0:n])
        for (int j = 0; j < n; j++)  // Update Bias
            bias[j] = bias[j] - (a * dbias[j]);
    }
#endif
}
