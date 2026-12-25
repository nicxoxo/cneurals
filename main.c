/**
 *  main.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de
 * l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona Created on: 31
 * gen. 2019 Last modified: fall 24 (curs 24-25) Author: ecesar, asikora
 *  Modified: Blanca Llauradó, Christian Germer
 *
 *  Descripció:
 *  Funció que entrena la xarxa neuronal definida + Funció que fa el test del
 * model entrenat + programa principal.
 *
 *  @todo: modificar funció d'entrenament per utilitzar epochs i batchs!!!
 *        Epochs, fet (23/01/25)
 *        Batchs implica canviar les funcions de back_propagation i
 * update_weights de training.c, de moment ho deixem com està Revisar
 * print_recognized
 */

#include "main.h"

#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

//-----------FREE INPUT------------
void freeInput(int np, char** input) {
    for (int i = 0; i < np; i++)
        free(input[i]);
    free(input);
}

//-----------FLATTEN PATTERNS------------
/**
 * @brief Copia un conjunt de patrons (char**, una fila reservada per separat
 * per patró) a un array contigu set[p*n + j], que es pot enviar a la GPU
 * amb una sola directiva.
 */
xin_t* flatten_patterns(char** set, int np, int n) {
    xin_t* flat = malloc((size_t)np * n * sizeof(xin_t));
    for (int p = 0; p < np; p++)
        for (int j = 0; j < n; j++)  // amb X_FLOAT, conversió a float aquí
            flat[(size_t)p * n + j] = set[p][j];
    return flat;
}

//-----------GPU DATA (NETWORK)------------
/**
 * @brief Primera còpia de la xarxa a la GPU (enter data).
 *
 * @details Pesos i biaixos es copien (copyin) perquè la CPU els ha
 * inicialitzat; la resta (activacions, z, deltes i gradients) només es
 * reserva (create) perquè la GPU els escriu abans de llegir-los. actv i z
 * tenen fwd_rows files (un batch o tot el test) i dz i dactv, bwd_rows (un
 * batch).
 *
 * dbias sí que es copia, a zero: back_prop no escriu mai el de la capa
 * d'entrada, però update_weights el fa servir (com a la versió original,
 * on init_deltas el posava a zero a cada batch).
 *
 * Es copien els vectors, no l'estructura lay: els kernels hi accedeixen amb
 * punters locals.
 */
void gpu_enter_network() {
    // Paràmetres: quatre blocs contigus per a tota la xarxa (vegeu
    // create_architecture). Els present(w[0:n*m]) dels kernels en troben
    // els trossos de cada capa.
    float *W = W_all, *dW = dW_all, *Bv = B_all, *dBv = dB_all;
    memset(dBv, 0, n_B * sizeof(float));
    #pragma acc enter data copyin(W[0:n_W], Bv[0:n_B], dBv[0:n_B]) create(dW[0:n_W])

    for (int i = 0; i < num_layers; i++) {
        int n = num_neurons[i];
        int nf = fwd_rows * n, nb = bwd_rows * n;
        float *actv = lay[i].actv, *z = lay[i].z;
        float *dactv = lay[i].dactv, *dz = lay[i].dz;
        #pragma acc enter data create(actv[0:nf], z[0:nf], dactv[0:nb], dz[0:nb])
    }
}

/**
 * @brief Allibera la xarxa de la GPU (exit data). Els pesos finals es baixen
 * (copyout) perquè la còpia de la CPU quedi actualitzada.
 */
void gpu_exit_network() {
    for (int i = 0; i < num_layers; i++) {
        int n = num_neurons[i];
        int nf = fwd_rows * n, nb = bwd_rows * n;
        float *actv = lay[i].actv, *z = lay[i].z;
        float *dactv = lay[i].dactv, *dz = lay[i].dz;
        #pragma acc exit data delete(actv[0:nf], z[0:nf], dactv[0:nb], dz[0:nb])
    }

    float *W = W_all, *dW = dW_all, *Bv = B_all, *dBv = dB_all;
    #pragma acc exit data copyout(W[0:n_W], Bv[0:n_B]) delete(dW[0:n_W], dBv[0:n_B])
}

//-----------PRINTRECOGNIZED------------
// out: les num_out_layer sortides del patró p
void printRecognized(int p, const float* out) {
    int imax = 0;

    for (int i = 1; i < num_out_layer; i++)
        if (out[i] > out[imax])
            imax = i;

    if (imax == Validation[p])
        total++;

    if (debug == 2) {
        printf("Patró %d sembla %c i és %d", p, '0' + imax,
               Validation[p]);
        for (int k = 0; k < num_out_layer; k++)
            printf("   %f", out[k]);
        printf("\n");
    }
}

/**
 * @brief Entrena la xarxa neuronal en base al conjunt d'entrenament
 *
 * @details Primer carrega tots els patrons d'entrenament (loadPatternSet)
 *          Després realitza num_epochs iteracions d'entrenament.
 *          Cada epoch fa:
 *              - Determina aleatòriament l'ordre en que es consideraran els
 * patrons (per evitar overfitting)
 *              - Per cada patró d'entrenament fa el forward_prop (reconeixament
 * del patró pel model actual) i el back_prop i update_weights (ajustament de
 * pesos i biaxos per provar de millorar la precisió del model)
 *
 * @see loadPatternSet, feed_input, forward_prop, back_prop, update_weights,
 * freeInput
 *
 */
void train_neural_net() {
    printf("\nTraining...\n");

    if ((input = loadPatternSet(num_training_patterns, dataset_training_path,
                                1)) == NULL) {
        printf("Loading Patterns: Error!!\n");
        exit(-1);
    }

    // Dataset i sortides desitjades en arrays contigus, i a la GPU un sol cop
    int n_in = num_neurons[0];
    X = flatten_patterns(input, num_training_patterns, n_in);
    Y = malloc((size_t)num_training_patterns * num_out_layer * sizeof(float));
    for (int p = 0; p < num_training_patterns; p++)
        for (int j = 0; j < num_out_layer; j++)
            Y[p * num_out_layer + j] = desired_outputs[p][j];
    freeInput(num_training_patterns, input);

    // Yb: sortides desitjades del batch actual (les omple feed_input_batch)
    Yb = malloc((size_t)batch_size * num_out_layer * sizeof(float));

    #pragma acc enter data copyin(X[0:num_training_patterns*n_in], \
                                  Y[0:num_training_patterns*num_out_layer]) \
                           create(Yb[0:batch_size*num_out_layer])

    int ranpat[num_training_patterns];

    for (int p = 0; p < num_training_patterns; p++)
        ranpat[p] = p;

    // ranpat es barreja a la CPU i s'envia a la GPU un cop per epoch
    // (update device), on el fa servir el gather del batch.
    #pragma acc enter data create(ranpat[0:num_training_patterns])

    // Acumulador de la loss: viu a la GPU (compute_loss hi suma cada patró)
    // i només es baixa un cop per epoch.
    float loss = 0;
    #pragma acc enter data create(loss)

#if defined(FUSE_LOSS)
    // Loss de cada patró de l'epoch (la calcula el backward de la sortida)
    Lp = malloc((size_t)num_training_patterns * sizeof(float));
    #pragma acc enter data create(Lp[0:num_training_patterns])
#endif

    // Gradient Descent
    for (int it = 0; it < num_epochs; it++) {
        loss = 0;
        #pragma acc update device(loss) ACC_ASYNC

        // Train patterns randomly. La barreja és seqüencial i es fa a la CPU
        // (mateix algorisme i llavor que la versió seqüencial).
        for (int p = 0; p < num_training_patterns; p++) {
            int x = rando();
            int np = (x * x) % num_training_patterns;
            int op = ranpat[p];
            ranpat[p] = ranpat[np];
            ranpat[np] = op;
        }
        // A la mateixa cua que els kernels: arriba abans del primer gather
        #pragma acc update device(ranpat[0:num_training_patterns]) ACC_ASYNC

        // Com a l'original, només es fan els batchs complets
        // (1934 / 50 = 38 batchs, 1900 patrons per epoch).
        int n_batches = num_training_patterns / batch_size;
        for (int nb = 0; nb < n_batches; nb++) {
#if defined(LOSS_Q2)
            // El gather i el forward del batch sobreescriuen actv i Yb, que
            // la loss del batch anterior (cua 2) encara pot estar llegint
            #pragma acc wait(2) async(1)
#endif
            feed_input_batch(ranpat, nb * batch_size, batch_size);
            forward_prop_batch(batch_size);
#if !defined(FUSE_LOSS)
            compute_loss_batch(batch_size, &loss);
#endif
            back_prop_batch(batch_size, nb * batch_size);
            update_weights();
        }
#if defined(FUSE_LOSS)
        loss_epoch_sum(n_batches * batch_size, &loss);
#endif

        // Única espera de l'epoch: la CPU no pot llegir la loss (ni tornar a
        // barrejar ranpat) fins que la cua ha acabat tots els batchs.
#if defined(LOSS_Q2)
        // La loss de l'últim batch es calcula a la cua 2
        #pragma acc wait(2) async(1)
#endif
        #pragma acc update host(loss) ACC_ASYNC
#ifdef USE_ASYNC
        #pragma acc wait  // totes les cues
#endif
        printf("Epoch %d Loss: %f\n", it, loss/num_training_patterns);
        if (debug == 1) getchar();
    }

#ifdef USE_ASYNC
    #pragma acc wait  // totes les cues
#endif
#if defined(FUSE_LOSS)
    #pragma acc exit data delete(Lp[0:num_training_patterns])
    free(Lp);
    Lp = NULL;
#endif
    #pragma acc exit data delete(loss, ranpat[0:num_training_patterns], \
                                 X[0:num_training_patterns*n_in], \
                                 Y[0:num_training_patterns*num_out_layer], \
                                 Yb[0:batch_size*num_out_layer])
    free(X);
    free(Y);
    free(Yb);
    X = NULL;
    Y = NULL;
    Yb = NULL;
}

//-----------TEST THE TRAINED NETWORK------------
void test_nn() {
    char** rSet;

    printf("\nTesting...\n");

    if ((rSet = loadPatternSet(num_test_patterns, dataset_test_path, 0)) ==
        NULL) {
        printf("Error!!\n");
        exit(-1);
    }

    int n_in = num_neurons[0];
    int n_out = num_neurons[num_layers - 1];
    float* out = lay[num_layers - 1].actv;
    xin_t* Xt = flatten_patterns(rSet, num_test_patterns, n_in);
    freeInput(num_test_patterns, rSet);
    #pragma acc enter data copyin(Xt[0:num_test_patterns*n_in])

    // Els buffers d'activació tenen fwd_rows >= num_test_patterns files
    // (create_architecture), així que el test es fa en blocs de fwd_rows
    // patrons; amb la configuració actual, tot d'un cop. Les sortides
    // (num_test_patterns x 10) es baixen un cop per bloc.
    for (int start = 0; start < num_test_patterns; start += fwd_rows) {
        int B = num_test_patterns - start;
        if (B > fwd_rows) B = fwd_rows;

        feed_input_rows(Xt, start, B);
        forward_prop_batch(B);
        #pragma acc update host(out[0:B*n_out]) ACC_ASYNC
#ifdef USE_ASYNC
        #pragma acc wait  // les sortides han d'haver arribat abans de llegir-les
#endif
        for (int b = 0; b < B; b++)
            printRecognized(start + b, out + b * n_out);
    }

    printf("\nTotal encerts = %d (/%d) \n", total, num_test_patterns);
#ifdef USE_ASYNC
    #pragma acc wait  // totes les cues
#endif
    #pragma acc exit data delete(Xt[0:num_test_patterns*n_in])
    free(Xt);
}

//-----------MAIN-----------//
int main(int argc, char** argv) {
    if (debug == 1)
        printf("argc = %d \n", argc);
    if (argc <= 1)
        readConfiguration("configuration/configfile.txt");
    else
        readConfiguration(argv[1]);

    if (debug == 1)
        printf("FINISH CONFIG \n");

    // Initialize the neural network module
    if (init() != SUCCESS_INIT) {
        printf("Error in Initialization...\n");
        exit(0);
    }

    // Primera còpia de la xarxa a la GPU. Es fa abans de començar a mesurar
    // perquè és part de la inicialització (com init) i inclou la creació del
    // context de la GPU.
    gpu_enter_network();

    // Start measuring time
    struct timeval begin;
    gettimeofday(&begin, 0);

    // Train
    train_neural_net();

    // Test
    test_nn();

    // Stop measuring time and calculate the elapsed time
    double elapsed = elapsedT(begin);

    // Res no s'allibera mentre hi hagi feina a la cua
#ifdef USE_ASYNC
    #pragma acc wait  // totes les cues
#endif
    gpu_exit_network();

    if (dinit() != SUCCESS_DINIT)
        printf("Error in Dinitialization...\n");

    printf("\n\nGoodbye! (%f sec)\n\n", elapsed);

    return 0;
}