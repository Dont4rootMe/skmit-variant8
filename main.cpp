#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <float.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef USE_MPI
#include <mpi.h>
#endif

// ==================== Parameters ====================

const double pi_min=-1.2, pi_max=1.2;

struct Params {
    int M, N, max_iter, steps, px, py;
    int test, self_test, help;
    double delta;
    const char *output, *solution, *history;
};

enum ProfilePhase {
    COEFFICIENTS, INITIALIZE, STENCIL, DOT_PRODUCTS, UPDATE, RESTART,
    DIRECTION, TRUE_RESIDUAL, STATISTICS,
    LOOP_TOTAL, HALO, COLLECTIVE, INIT, FINISH, TOTAL, PROFILE_COUNT
};

const char *const loop_names[] = {
    "coefficients", "initialize", "stencil", "dot_products", "update",
    "restart", "direction", "true_residual", "statistics"
};
static_assert(sizeof(loop_names)/sizeof(loop_names[0])==LOOP_TOTAL,"Missing loop name");

struct World {
    int rank, size, px, py, cx, cy;
    double seconds[PROFILE_COUNT];
#ifdef USE_MPI
    MPI_Comm cart;
    int left, right, down, up;
#endif
};

struct Grid {
    Params *o;
    World *w;
    int i0, j0, nx, ny, stride;
    double hx, hy, weight, eps, ax, ay, lam;
    double *b, *d;
#ifdef USE_MPI
    MPI_Datatype face;
#endif
};

struct Step {
    int it;
    double update, residual, energy;
};

struct Result {
    int it, restarts, ok;
    size_t steps;
    double time, setup, finished_at, update, residual, relative, energy;
    double norm, min, max, error;
    double *x;
    Step *hist;
};

void fail(const char *s) {
    int rank = 0;
#ifdef USE_MPI
    int ready = 0, finalized = 0;
    MPI_Initialized(&ready);
    MPI_Finalized(&finalized);
    ready = ready && !finalized;
    if (ready) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    fprintf(stderr, "rank %d: %s\n", rank, s);
#ifdef USE_MPI
    if (ready) MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    exit(1);
}

void *allocate(size_t n, size_t size) {
    void *p = calloc(n, size);
    if (!p) fail("Not enough memory");
    return p;
}

double timer() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int read_int(const char *s) {
    char *end;
    errno = 0;
    long n = strtol(s, &end, 10);
    if (errno || end == s || *end || n < 0 || n > INT_MAX)
        fail("Invalid nonnegative integer argument");
    return (int)n;
}

void read_args(int argc, char **argv, Params *o) {
    memset(o, 0, sizeof(*o));
    o->M = 80; o->N = 80; o->delta = 1e-8;
    o->output = ""; o->solution = ""; o->history = "";
    for (int k = 1; k < argc; k++) {
        const char *a = argv[k];
        if (!strcmp(a, "--test-manufactured")) { o->test = 1; continue; }
        if (!strcmp(a, "--self-test")) { o->self_test = 1; continue; }
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) { o->help = 1; continue; }
        if (++k >= argc) fail("Missing option value");
        const char *v = argv[k];
        if (!strcmp(a, "--M")) o->M = read_int(v);
        else if (!strcmp(a, "--N")) o->N = read_int(v);
        else if (!strcmp(a, "--max-iter")) o->max_iter = read_int(v);
        else if (!strcmp(a, "--steps")) {
            o->steps = read_int(v);
            if (!o->steps) fail("Steps must be positive");
        }
        else if (!strcmp(a, "--px")) o->px = read_int(v);
        else if (!strcmp(a, "--py")) o->py = read_int(v);
        else if (!strcmp(a, "--output")) o->output = v;
        else if (!strcmp(a, "--solution")) o->solution = v;
        else if (!strcmp(a, "--history")) o->history = v;
        else if (!strcmp(a, "--delta")) {
            char *end;
            errno = 0; o->delta = strtod(v, &end);
            if (errno || end == v || *end) fail("Invalid delta");
        }
        else fail("Unknown option");
    }
    if (o->M < 2 || o->N < 2 || o->M > INT_MAX-2 || o->N > INT_MAX-2)
        fail("M and N must be at least 2");
    if (!(o->delta > 0) || !isfinite(o->delta)) fail("Delta must be positive and finite");
    long long n = (long long)(o->M-1)*(o->N-1);
    if (n > INT_MAX) fail("Too many unknowns");
    if (!o->max_iter) o->max_iter = n < 200000 ? (int)n : 200000;
    if (o->max_iter > n) o->max_iter = (int)n;
    if ((*o->output && (!strcmp(o->output,o->solution) || !strcmp(o->output,o->history))) ||
        (*o->solution && !strcmp(o->solution,o->history))) fail("Output paths must differ");
}

// ==================== Domain partition ====================

int cut(int n, int p, int k) {
    int rest = n % p;
    return k*(n/p) + (k < rest ? k : rest);
}

int valid_shape(int M, int N, int px, int py) {
    if (px < 1 || py < 1 || px > M || py > N) return 0;
    for (int i=0; i<px; i++) {
        for (int j=0; j<py; j++) {
            int nx = cut(M,px,i+1)-cut(M,px,i);
            int ny = cut(N,py,j+1)-cut(N,py,j);
            if (nx-(i==px-1)<1 || ny-(j==py-1)<1) return 0;
            if (2LL*(nx+1)<ny+1 || 2LL*(ny+1)<nx+1) return 0;
        }
    }
    return 1;
}

void make_world(Params *o, World *w) {
    memset(w, 0, sizeof(*w));
    w->size = 1;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &w->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &w->size);
#endif
    double best = DBL_MAX;
    for (int x=1; x<=w->size; x++) {
        if (w->size % x) continue;
        int y = w->size/x;
        if ((o->px && x!=o->px) || (o->py && y!=o->py)) continue;
        if (!valid_shape(o->M,o->N,x,y)) continue;
        double score = fabs(log(((double)o->M/x+1)/((double)o->N/y+1)));
        if (score < best) { best=score; w->px=x; w->py=y; }
    }
    if (!w->px) fail("No process grid with domain node aspect in [1/2,2]");
#ifdef USE_MPI
    int dims[2] = {w->px,w->py}, periods[2] = {0,0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&w->cart);
    MPI_Cart_coords(w->cart,w->rank,2,coords);
    w->cx=coords[0]; w->cy=coords[1];
    MPI_Cart_shift(w->cart,0,1,&w->left,&w->right);
    MPI_Cart_shift(w->cart,1,1,&w->down,&w->up);
#endif
}

void sum(World *w, double *v, int n) {
#ifdef USE_MPI
    MPI_Allreduce(MPI_IN_PLACE,v,n,MPI_DOUBLE,MPI_SUM,w->cart);
#else
    (void)w; (void)v; (void)n;
#endif
}

void solve_sum(World *w, double *v, int n) {
#ifdef USE_MPI
    double start=timer();
#endif
    sum(w,v,n);
#ifdef USE_MPI
    w->seconds[COLLECTIVE]+=timer()-start;
#endif
}

double maximum(World *w, double x) {
#ifdef USE_MPI
    double y;
    MPI_Allreduce(&x,&y,1,MPI_DOUBLE,MPI_MAX,w->cart);
    return y;
#else
    (void)w; return x;
#endif
}

double minimum(World *w, double x) {
#ifdef USE_MPI
    double y;
    MPI_Allreduce(&x,&y,1,MPI_DOUBLE,MPI_MIN,w->cart);
    return y;
#else
    (void)w; return x;
#endif
}

// ==================== Grid and coefficients ====================

double overlap(double l, double r, double a, double b) {
    return fmax(0.0, fmin(r,b)-fmax(l,a));
}

double grid_coord(int i, int n) {
    return (12.0*i-6.0*n)/(5.0*n);
}

double area_fraction(int i, int j, int M, int N) {
    double xl=12.0*i-6, xr=12.0*i+6, yl=12.0*j-6, yr=12.0*j+6;
    double a=overlap(xl,xr,M,11.0*M)*overlap(yl,yr,N,11.0*N);
    double b=overlap(xl,xr,6.0*M,11.0*M)*overlap(yl,yr,6.0*N,11.0*N);
    return (a-b)/144;
}

size_t id(Grid *g, int i, int j) {
    return (size_t)i*g->stride+j;
}

size_t count(Grid *g) {
    return ((size_t)g->nx+2)*(g->ny+2);
}

void make_grid(Params *o, World *w, Grid *g) {
    memset(g,0,sizeof(*g));
    g->o=o; g->w=w;
    g->i0=cut(o->M,w->px,w->cx)+1;
    g->j0=cut(o->N,w->py,w->cy)+1;
    g->nx=cut(o->M,w->px,w->cx+1)-g->i0+1-(w->cx==w->px-1);
    g->ny=cut(o->N,w->py,w->cy+1)-g->j0+1-(w->cy==w->py-1);
    g->stride=g->ny+2;

    g->hx=(pi_max-pi_min)/o->M; g->hy=(pi_max-pi_min)/o->N;
    g->weight=g->hx*g->hy;
    double h=fmax(g->hx,g->hy);
    g->eps=h*h;
    g->ax=1/(g->hx*g->hx); g->ay=1/(g->hy*g->hy);
    double sx=sin(g->hx/2), sy=sin(g->hy/2);
    g->lam=4*sx*sx*g->ax+4*sy*sy*g->ay;
    g->b=(double*)allocate(count(g),sizeof(double));
    g->d=(double*)allocate(count(g),sizeof(double));

    double start=timer();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
        int gi=g->i0+i-1, gj=g->j0+j-1;
        double x=grid_coord(gi,o->M), y=grid_coord(gj,o->N);
        double s=area_fraction(gi,gj,o->M,o->N);
        double phi=sin(x+y);
        size_t k=id(g,i,j);
        g->d[k]=2*g->ax+2*g->ay+(1-s)/(g->eps*g->eps);
        g->b[k]=(o->test ? 2*phi : s)-g->lam*phi;
    }
    w->seconds[COEFFICIENTS]+=timer()-start;
#ifdef USE_MPI
    MPI_Type_vector(g->nx,1,g->stride,MPI_DOUBLE,&g->face);
    MPI_Type_commit(&g->face);
#endif
}

// ==================== Matrix operations ====================

void apply(Grid *g, double *x, double *a) {
    World *w=g->w;
#ifdef USE_MPI
    double halo_start=timer();
    MPI_Sendrecv(x+id(g,1,1),g->ny,MPI_DOUBLE,w->left,11,
                 x+id(g,g->nx+1,1),g->ny,MPI_DOUBLE,w->right,11,w->cart,MPI_STATUS_IGNORE);
    MPI_Sendrecv(x+id(g,g->nx,1),g->ny,MPI_DOUBLE,w->right,12,
                 x+id(g,0,1),g->ny,MPI_DOUBLE,w->left,12,w->cart,MPI_STATUS_IGNORE);
    MPI_Sendrecv(x+id(g,1,1),1,g->face,w->down,13,
                 x+id(g,1,g->ny+1),1,g->face,w->up,13,w->cart,MPI_STATUS_IGNORE);
    MPI_Sendrecv(x+id(g,1,g->ny),1,g->face,w->up,14,
                 x+id(g,1,0),1,g->face,w->down,14,w->cart,MPI_STATUS_IGNORE);
    w->seconds[HALO]+=timer()-halo_start;
#endif
    double start=timer();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
        size_t k=id(g,i,j);
        a[k]=g->d[k]*x[k]-g->ax*(x[k-g->stride]+x[k+g->stride])-g->ay*(x[k-1]+x[k+1]);
    }
    w->seconds[STENCIL]+=timer()-start;
}

double dot(Grid *g, double *a, double *b) {
    double s=0;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:s) schedule(static)
#endif
    for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
        size_t k=id(g,i,j); s+=a[k]*b[k];
    }
    sum(g->w,&s,1);
    return g->weight*s;
}

void true_state(Grid *g, double *x, double *r, double *a, double *res, double *energy) {
    apply(g,x,a);
    double r2=0,e=0;
    double start=timer();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:r2,e) schedule(static)
#endif
    for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
        size_t k=id(g,i,j);
        r[k]=g->b[k]-a[k]; r2+=r[k]*r[k];
        e+=x[k]*(0.5*a[k]-g->b[k]);
    }
    g->w->seconds[TRUE_RESIDUAL]+=timer()-start;
    double v[2]={r2,e}; solve_sum(g->w,v,2);
    *res=sqrt(fmax(0.0,g->weight*v[0]));
    *energy=g->weight*v[1];
}

void save_step(Result *r) {
    if (!r->hist) return;
    Step *s=r->hist+r->steps++;
    s->it=r->it; s->update=r->update;
    s->residual=r->residual; s->energy=r->energy;
}

// ==================== Conjugate gradients ====================

void solve(Grid *g, Result *out, double process_start) {
    memset(out,0,sizeof(*out));
    const bool fixed_steps=g->o->steps>0;
    const int limit=fixed_steps ? g->o->steps : g->o->max_iter;
    double *seconds=g->w->seconds;
    size_t n=count(g);
    out->x=(double*)allocate(n,sizeof(double));
    double *r=(double*)allocate(n,sizeof(double));
    double *z=(double*)allocate(n,sizeof(double));
    double *p=(double*)allocate(n,sizeof(double));
    double *a=(double*)allocate(n,sizeof(double));
    double *old=(double*)allocate(n,sizeof(double));
    memcpy(r,g->b,n*sizeof(double));
    if (*g->o->history) out->hist=(Step*)allocate((size_t)limit+1,sizeof(Step));
#ifdef USE_MPI
    MPI_Barrier(g->w->cart);
#endif
    double start=timer();
    seconds[INIT]=start-process_start;
    double rho=0,b2=0;
    double loop_start=timer();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:rho,b2) schedule(static)
#endif
    for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
        size_t k=id(g,i,j);
        z[k]=r[k]/g->d[k]; p[k]=z[k];
        rho+=r[k]*z[k]; b2+=r[k]*r[k];
    }
    seconds[INITIALIZE]+=timer()-loop_start;
    double v[2]={rho,b2}; solve_sum(g->w,v,2);
    rho=v[0]*g->weight; b2=v[1]*g->weight;
    out->residual=sqrt(b2);
    save_step(out);
    if (!fixed_steps && b2==0) out->ok=1;
    double prev=0;

    for (int step=0; step<limit && !out->ok; step++) {
        int it=step+1;
        apply(g,p,a);
        double pa=0,pp=0;
        loop_start=timer();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:pa,pp) schedule(static)
#endif
        for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
            size_t k=id(g,i,j); pa+=p[k]*a[k]; pp+=p[k]*p[k];
        }
        seconds[DOT_PRODUCTS]+=timer()-loop_start;
        double dots[2]={pa,pp}; solve_sum(g->w,dots,2);
        pa=dots[0]*g->weight; pp=dots[1]*g->weight;
        if (!(pa>0) || !(rho>0) || !isfinite(pa) || !isfinite(rho)) fail("PCG scalar product breakdown");
        double alpha=rho/pa;
        double next=0,r2=0,e=0;
        loop_start=timer();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:next,r2,e) schedule(static)
#endif
        for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
            size_t k=id(g,i,j);
            old[k]=out->x[k]; out->x[k]+=alpha*p[k];
            r[k]-=alpha*a[k]; z[k]=r[k]/g->d[k];
            next+=r[k]*z[k]; r2+=r[k]*r[k];
            e-=0.5*(g->b[k]+r[k])*out->x[k];
        }
        seconds[UPDATE]+=timer()-loop_start;
        double s[3]={next,r2,e}; solve_sum(g->w,s,3);
        next=s[0]*g->weight;
        out->it=it; out->update=fabs(alpha)*sqrt(fmax(0.0,pp));
        out->residual=sqrt(fmax(0.0,s[1]*g->weight));
        out->energy=s[2]*g->weight;
        double tol=128*DBL_EPSILON*(1+fabs(prev)+fabs(out->energy));
        if (!isfinite(out->update) || !isfinite(out->residual) || !isfinite(out->energy)) fail("Nonfinite PCG state");

        if (out->energy > prev+tol) {
            double er=0,rr=0,eo=0,ro=0;
            true_state(g,out->x,r,a,&rr,&er);
            true_state(g,old,z,a,&ro,&eo);
            if (er > eo+tol) {
                double *tmp=out->x; out->x=old; old=tmp;
                tmp=r; r=z; z=tmp;
                out->energy=eo; out->residual=ro;
                out->restarts++;
                if (out->restarts>20) fail("More than 20 PCG energy restarts");
            }
            else { out->energy=er; out->residual=rr; }
            rho=0;
            loop_start=timer();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:rho) schedule(static)
#endif
            for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
                size_t k=id(g,i,j);
                z[k]=r[k]/g->d[k]; p[k]=z[k]; rho+=r[k]*z[k];
            }
            seconds[RESTART]+=timer()-loop_start;
            solve_sum(g->w,&rho,1); rho*=g->weight;
            prev=out->energy; save_step(out);
            if (!fixed_steps && rho==0) out->ok=1;
            continue;
        }

        prev=out->energy; save_step(out);
        if (!fixed_steps && (out->update<g->o->delta || next==0)) { out->ok=1; break; }
        double beta=next/rho;
        rho=next;
        loop_start=timer();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
            size_t k=id(g,i,j); p[k]=z[k]+beta*p[k];
        }
        seconds[DIRECTION]+=timer()-loop_start;
    }
    true_state(g,out->x,r,a,&out->residual,&out->energy);
    out->relative=b2>0 ? out->residual/sqrt(b2) : 0;
    out->finished_at=timer();
    out->time=maximum(g->w,out->finished_at-start);

    double norm=0,lo=DBL_MAX,hi=-DBL_MAX,err=0;
    loop_start=timer();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) reduction(+:norm) reduction(min:lo) reduction(max:hi,err) schedule(static)
#endif
    for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
        size_t k=id(g,i,j);
        double x=grid_coord(g->i0+i-1,g->o->M), y=grid_coord(g->j0+j-1,g->o->N);
        double u=sin(x+y)+out->x[k];
        norm+=u*u; lo=fmin(lo,u); hi=fmax(hi,u);
        err=fmax(err,fabs(out->x[k]));
    }
    seconds[STATISTICS]+=timer()-loop_start;
    if (g->w->rank==0) {
        for (int i=0; i<=g->o->M; i++) for (int side=0; side<2; side++) {
            double u=sin(grid_coord(i,g->o->M)+(side ? pi_max : pi_min));
            lo=fmin(lo,u); hi=fmax(hi,u);
        }
        for (int j=0; j<=g->o->N; j++) for (int side=0; side<2; side++) {
            double u=sin(grid_coord(j,g->o->N)+(side ? pi_max : pi_min));
            lo=fmin(lo,u); hi=fmax(hi,u);
        }
    }
    sum(g->w,&norm,1);
    out->norm=sqrt(g->weight*norm);
    out->min=minimum(g->w,lo); out->max=maximum(g->w,hi);
    out->error=maximum(g->w,err);
    free(r); free(z); free(p); free(a); free(old);
}

// ==================== Output ====================

const char *mode() {
#if defined(USE_MPI) && defined(_OPENMP)
    return "hybrid";
#elif defined(USE_MPI)
    return "mpi";
#elif defined(_OPENMP)
    return "omp";
#else
    return "seq";
#endif
}

int threads() {
    int n=1;
#ifdef _OPENMP
#pragma omp parallel
    {
#pragma omp single
        n=omp_get_num_threads();
    }
#endif
    return n;
}

void json_string(FILE *f, const char *s) {
    fputc('"',f);
    for (; *s; s++) {
        unsigned char c=(unsigned char)*s;
        if (c=='"' || c=='\\') { fputc('\\',f); fputc(c,f); }
        else if (c<32) fprintf(f,"\\u%04x",(unsigned int)c);
        else fputc(c,f);
    }
    fputc('"',f);
}

void print_json(FILE *f, Grid *g, Result *r, int nt) {
    const double *seconds=g->w->seconds;
    fprintf(f,"{\n  \"mode\": \"%s\",\n",mode());
    fprintf(f,"  \"M\": %d, \"N\": %d,\n",g->o->M,g->o->N);
    fprintf(f,"  \"pi_bounds\": {\"x\": [%.1f, %.1f], \"y\": [%.1f, %.1f]},\n",pi_min,pi_max,pi_min,pi_max);
    fprintf(f,"  \"hx\": %.17g, \"hy\": %.17g,\n",g->hx,g->hy);
    fprintf(f,"  \"delta\": %.17g, \"epsilon\": %.17g,\n",g->o->delta,g->eps);
    fprintf(f,"  \"ranks\": %d, \"threads\": %d, \"px\": %d, \"py\": %d,\n",g->w->size,nt,g->w->px,g->w->py);
    fprintf(f,"  \"iterations\": %d, \"restarts\": %d, \"converged\": %s,\n",r->it,r->restarts,r->ok ? "true" : "false");
    fprintf(f,"  \"steps_requested\": %d,\n",g->o->steps);
    fprintf(f,"  \"solve_seconds\": %.17g, \"setup_seconds\": %.17g,\n",r->time,r->setup);
    fprintf(f,"  \"total_seconds\": %.17g, \"init_seconds\": %.17g, \"finish_seconds\": %.17g,\n",
            seconds[TOTAL],seconds[INIT],seconds[FINISH]);
    fprintf(f,"  \"loops_seconds\": %.17g, \"halo_seconds\": %.17g, \"collective_seconds\": %.17g,\n",
            seconds[LOOP_TOTAL],seconds[HALO],seconds[COLLECTIVE]);
    fprintf(f,"  \"h2d_seconds\": 0, \"d2h_seconds\": 0,\n");
    fprintf(f,"  \"loops\": {\n");
    for (int i=0; i<LOOP_TOTAL; i++) {
        fprintf(f,"    \"%s\": %.17g%s\n",loop_names[i],seconds[i],i+1<LOOP_TOTAL ? "," : "");
    }
    fprintf(f,"  },\n");
    fprintf(f,"  \"update_norm\": %.17g, \"residual_l2\": %.17g, \"residual_rel\": %.17g,\n",r->update,r->residual,r->relative);
    fprintf(f,"  \"energy\": %.17g, \"energy_variable\": \"correction c=w-sin(x+y)\",\n",r->energy);
    fprintf(f,"  \"residual_reference\": \"correction RHS F+Delta_h sin(x+y)\",\n");
    fprintf(f,"  \"solution_l2\": %.17g, \"solution_min\": %.17g, \"solution_max\": %.17g,\n",r->norm,r->min,r->max);
    fprintf(f,"  \"test_manufactured\": %s,\n",g->o->test ? "true" : "false");
    if (g->o->test) fprintf(f,"  \"max_manufactured_error\": %.17g,\n",r->error);
    char host[256]={0}; gethostname(host,sizeof(host)-1);
    fprintf(f,"  \"hostname\": "); json_string(f,host);
    fprintf(f,", \"compiler\": "); json_string(f,__VERSION__);
    fprintf(f,"\n}\n");
}

void write_result(Grid *g, Result *r, int nt) {
    if (g->w->rank) return;
    if (*g->o->output) {
        FILE *f=fopen(g->o->output,"w");
        if (!f) fail("Cannot create result JSON");
        print_json(f,g,r,nt);
        if (ferror(f) || fclose(f)) fail("Could not write result JSON");
    }
    print_json(stdout,g,r,nt);
}

void write_history(Grid *g, Result *r) {
    if (g->w->rank || !*g->o->history) return;
    FILE *f=fopen(g->o->history,"w");
    if (!f) fail("Cannot create history CSV");
    fprintf(f,"iteration,update_norm,residual_l2,energy\n");
    for (size_t k=0; k<r->steps; k++) {
        Step *s=r->hist+k;
        fprintf(f,"%d,%.17g,%.17g,%.17g\n",s->it,s->update,s->residual,s->energy);
    }
    if (ferror(f) || fclose(f)) fail("Could not write history CSV");
}

void write_solution(Grid *g, Result *r) {
    if (!*g->o->solution) return;
    int size=g->w->size;
    double *local=(double*)allocate((size_t)g->nx*g->ny,sizeof(double));
    for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++)
        local[(size_t)(i-1)*g->ny+j-1]=r->x[id(g,i,j)];
    int meta[4]={g->i0,g->j0,g->nx,g->ny};
    int *data=(int*)allocate(4*size,sizeof(int));
    int *counts=(int*)allocate(size,sizeof(int));
    int *offsets=(int*)allocate(size,sizeof(int));
    double *all=NULL;
#ifdef USE_MPI
    MPI_Gather(meta,4,MPI_INT,data,4,MPI_INT,0,g->w->cart);
    if (!g->w->rank) {
        int off=0;
        for (int k=0; k<size; k++) {
            counts[k]=data[4*k+2]*data[4*k+3]; offsets[k]=off; off+=counts[k];
        }
        all=(double*)allocate(off,sizeof(double));
    }
    MPI_Gatherv(local,g->nx*g->ny,MPI_DOUBLE,all,counts,offsets,MPI_DOUBLE,0,g->w->cart);
#else
    memcpy(data,meta,sizeof(meta));
    counts[0]=g->nx*g->ny; offsets[0]=0;
    all=local; local=NULL;
#endif
    if (!g->w->rank) {
        int M=g->o->M,N=g->o->N;
        double *u=(double*)allocate((size_t)(M+1)*(N+1),sizeof(double));
        for (int k=0; k<size; k++) {
            int i0=data[4*k],j0=data[4*k+1],nx=data[4*k+2],ny=data[4*k+3];
            for (int i=0; i<nx; i++) for (int j=0; j<ny; j++)
                u[(size_t)(i0+i)*(N+1)+j0+j]=all[offsets[k]+(size_t)i*ny+j];
        }
        FILE *f=fopen(g->o->solution,"w");
        if (!f) fail("Cannot create solution CSV");
        fprintf(f,"i,j,x,y,u,in_domain\n");
        for (int i=0; i<=M; i++) for (int j=0; j<=N; j++) {
            double x=grid_coord(i,M),y=grid_coord(j,N);
            int inside=x>-1 && x<1 && y>-1 && y<1 && (x<0 || y<0);
            fprintf(f,"%d,%d,%.17g,%.17g,%.17g,%d\n",i,j,x,y,sin(x+y)+u[(size_t)i*(N+1)+j],inside);
        }
        if (ferror(f) || fclose(f)) fail("Could not write solution CSV");
        free(u);
    }
    free(local); free(all); free(data); free(counts); free(offsets);
}

// ==================== Checks ====================

void self_test(Grid *g) {
    if (!(pi_min < -1 && pi_max > 1) ||
        grid_coord(0,24)!=pi_min || grid_coord(24,24)!=pi_max ||
        grid_coord(2,24)!=-1 || grid_coord(12,24)!=0 || grid_coord(22,24)!=1 ||
        area_fraction(7,17,24,24)!=1 ||
        area_fraction(17,17,24,24)!=0 ||
        area_fraction(12,17,24,24)!=0.5 ||
        area_fraction(12,12,24,24)!=0.75 ||
        area_fraction(1,7,24,24)!=0 ||
        area_fraction(2,7,24,24)!=0.5 ||
        area_fraction(2,2,24,24)!=0.25) fail("Geometry check failed");
    if (!valid_shape(80,80,1,2) || !valid_shape(80,80,2,1) || !valid_shape(400,600,2,4)) fail("Partition check failed");
    double owned=(double)g->nx*g->ny; sum(g->w,&owned,1);
    if (owned!=(double)(g->o->M-1)*(g->o->N-1)) fail("Unknown ownership check failed");

    size_t n=count(g);
    double *a=(double*)allocate(n,sizeof(double)),*b=(double*)allocate(n,sizeof(double));
    double *aa=(double*)allocate(n,sizeof(double)),*ab=(double*)allocate(n,sizeof(double));
    for (int i=1; i<=g->nx; i++) for (int j=1; j<=g->ny; j++) {
        int gi=g->i0+i-1,gj=g->j0+j-1;
        a[id(g,i,j)]=sin(0.13*gi+0.17*gj); b[id(g,i,j)]=cos(0.19*gi-0.07*gj);
    }
    apply(g,a,aa); apply(g,b,ab);
    double x=dot(g,a,ab),y=dot(g,b,aa),z=dot(g,a,aa);
    if (!(z>0) || fabs(x-y)>1e-11*(1+fabs(x)+fabs(y))) fail("Operator symmetry/positivity check failed");
    free(a); free(b); free(aa); free(ab);
    if (!g->w->rank) printf("{\"self_test\":\"passed\",\"mode\":\"%s\",\"ranks\":%d,\"px\":%d,\"py\":%d}\n",mode(),g->w->size,g->w->px,g->w->py);
}

// ==================== Main ====================

int main(int argc, char **argv) {
    double process_start=timer();
#ifdef USE_MPI
    int provided=0;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    if (provided<MPI_THREAD_FUNNELED) fail("MPI_THREAD_FUNNELED unavailable");
#endif
    Params o;
    read_args(argc,argv,&o);
    World w; Grid g; Result r;
    int code=0, nt=1;
    if (o.help) {
        int rank=0;
#ifdef USE_MPI
        MPI_Comm_rank(MPI_COMM_WORLD,&rank);
#endif
        if (!rank) printf("Usage: solver [--M 80 --N 80 --delta 1e-8 --max-iter K] [--steps K]\n"
                          "  [--output result.json] [--solution solution.csv] [--history history.csv]\n"
                          "  [--px PX --py PY] [--test-manufactured] [--self-test]\n"
                          "M,N count intervals; max-iter is capped by (M-1)(N-1).\n"
                          "--steps runs K PCG iterations regardless of tolerance and reports no convergence.\n");
    }
    else {
        double start=timer();
        make_world(&o,&w); make_grid(&o,&w,&g);
        nt=threads();
        double setup=maximum(&w,timer()-start);
        if (o.self_test) self_test(&g);
        else {
            solve(&g,&r,process_start); r.setup=setup;
            write_solution(&g,&r); write_history(&g,&r);
            code=(o.steps ? r.it==o.steps : r.ok) ? 0 : 2;
            free(r.x); free(r.hist);
        }
        free(g.b); free(g.d);
#ifdef USE_MPI
        MPI_Type_free(&g.face); MPI_Comm_free(&w.cart);
#endif
    }
    bool profile=!o.help && !o.self_test;
    if (profile) {
        for (int i=0; i<LOOP_TOTAL; i++) w.seconds[LOOP_TOTAL]+=w.seconds[i];
        double before_finalize=timer();
        w.seconds[TOTAL]=before_finalize-process_start;
        w.seconds[FINISH]=before_finalize-r.finished_at;
#ifdef USE_MPI
        MPI_Allreduce(MPI_IN_PLACE,w.seconds,PROFILE_COUNT,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
#endif
    }
#ifdef USE_MPI
    MPI_Finalize();
#endif
    if (profile && !w.rank) {
        double end=timer();
        // MPI cannot reduce after finalization. Include rank 0's complete
        // interval and the maxima sampled on all ranks before finalization.
        w.seconds[TOTAL]=fmax(w.seconds[TOTAL],end-process_start);
        w.seconds[FINISH]=fmax(w.seconds[FINISH],end-r.finished_at);
        write_result(&g,&r,nt);
    }
    return code;
}
