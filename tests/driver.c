/*
 * Test driver for the C API. Reads commands from stdin:
 *   m <date> <home> <away> <hg> <ag> [<hs> <as> [<hxg> <axg>]]   add a match
 *   p <home> <away> [<as_of>]                       fit and print probabilities
 * The token NULL stands for a null pointer.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "predictor.h"

#define MAX_MATCHES 20000

static char *field(char *s) {
    if (!s || !strcmp(s, "NULL")) return NULL;
    char *copy = malloc(strlen(s) + 1);
    strcpy(copy, s);
    return copy;
}

int main(void) {
    static Match history[MAX_MATCHES];
    static char *owned[3 * MAX_MATCHES];
    int n = 0, n_owned = 0;
    char line[256];
    while (fgets(line, sizeof line, stdin)) {
        char *f[11] = {0};
        int k = 0;
        for (char *t = strtok(line, " \n"); t && k < 11; t = strtok(NULL, " \n")) f[k++] = t;
        if (k == 0) continue;
        if (f[0][0] == 'm' && n < MAX_MATCHES) {
            Match m = {0};
            m.date = owned[n_owned++] = field(f[1]);
            m.home = owned[n_owned++] = field(f[2]);
            m.away = owned[n_owned++] = field(f[3]);
            m.home_goals = atoi(f[4]);
            m.away_goals = atoi(f[5]);
            if (k >= 8) {
                m.has_shots = 1;
                m.home_shots = atoi(f[6]);
                m.away_shots = atoi(f[7]);
            }
            if (k == 10) {
                m.has_xg = 1;
                m.home_xg = atof(f[8]);
                m.away_xg = atof(f[9]);
            }
            history[n++] = m;
        } else if (f[0][0] == 'p') {
            const char *home = strcmp(f[1], "NULL") ? f[1] : NULL;
            const char *away = strcmp(f[2], "NULL") ? f[2] : NULL;
            Model *model = model_fit(history, n, f[3]);
            double p[3];
            model_predict(model, home, away, p);
            printf("%.10f %.10f %.10f %d\n", p[0], p[1], p[2], model_knows(model, home));
            model_free(model);
        }
    }
    for (int i = 0; i < n_owned; i++) free(owned[i]);
    return 0;
}
