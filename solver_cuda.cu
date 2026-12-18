#include <cuda_runtime.h>
#define USE_MPI
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <float.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>

#include <mpi.h>

// ==================== Parameters ====================

const double pi_min=-1.2, pi_max=1.2;

struct Params {
    int M, N, max_iter, px, py;
    int test, steps, help;
    double delta;
    const char *output, *solution, *history;
};

struct World {
    int rank, size, px, py, cx, cy;
    MPI_Comm cart;
    int left, right, down, up;
};

struct Step {
    int it;
    double update, residual, energy;
};

struct Result {
    int it, restarts, ok, steps;
    double time, setup, update, residual, relative, energy;
    double norm, min, max, error;
    double *x;
    Step *hist;
};

void fail(const char *s) {
    int rank = 0;
    int ready = 0;
    MPI_Initialized(&ready);
    int final=0; if (ready) MPI_Finalized(&final);
    if (ready && !final) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    fprintf(stderr, "rank %d: %s\n", rank, s);
    if (ready && !final) MPI_Abort(MPI_COMM_WORLD, 1);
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
        if (!strcmp(a, "--help") || !strcmp(a, "-h")) { o->help = 1; continue; }
        if (++k >= argc) fail("Missing option value");
        const char *v = argv[k];
        if (!strcmp(a, "--M")) o->M = read_int(v);
        else if (!strcmp(a, "--N")) o->N = read_int(v);
        else if (!strcmp(a, "--max-iter")) o->max_iter = read_int(v);
        else if (!strcmp(a, "--steps")) o->steps = read_int(v);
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
    if (o->steps > n) fail("Too many steps");
    if (o->steps) o->max_iter=o->steps;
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
    MPI_Comm_rank(MPI_COMM_WORLD, &w->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &w->size);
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
    int dims[2] = {w->px,w->py}, periods[2] = {0,0}, coords[2];
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&w->cart);
    MPI_Cart_coords(w->cart,w->rank,2,coords);
    w->cx=coords[0]; w->cy=coords[1];
    MPI_Cart_shift(w->cart,0,1,&w->left,&w->right);
    MPI_Cart_shift(w->cart,1,1,&w->down,&w->up);
}

__host__ __device__ double coordinate(int i, int intervals) {
    return (12.0*i-6.0*intervals)/(5.0*intervals);
}

__device__ int cell_overlap(int i, long long left, long long right) {
    long long cell_left=12LL*i-6, cell_right=12LL*i+6;
    long long lo=cell_left>left ? cell_left : left;
    long long hi=cell_right<right ? cell_right : right;
    return hi>lo ? (int)(hi-lo) : 0;
}

__device__ double area_fraction(int i, int j, int M, int N) {
    int outer=cell_overlap(i,M,11LL*M)*cell_overlap(j,N,11LL*N);
    int removed=cell_overlap(i,6LL*M,11LL*M)*cell_overlap(j,6LL*N,11LL*N);
    return (outer-removed)/144.0;
}

void save_step(Result *r) {
    if (!r->hist) return;
    Step *s=r->hist+r->steps++;
    s->it=r->it; s->update=r->update;
    s->residual=r->residual; s->energy=r->energy;
}

// ==================== Conjugate gradients ====================

struct Grid {
    Params *o;
    World *w;
    int i0,j0,nx,ny,stride;
};

size_t id(Grid *g,int i,int j) { return (size_t)i*g->stride+j; }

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
    MPI_Gather(meta,4,MPI_INT,data,4,MPI_INT,0,g->w->cart);
    if (!g->w->rank) {
        int off=0;
        for (int k=0; k<size; k++) {
            counts[k]=data[4*k+2]*data[4*k+3]; offsets[k]=off; off+=counts[k];
        }
        all=(double*)allocate(off,sizeof(double));
    }
    MPI_Gatherv(local,g->nx*g->ny,MPI_DOUBLE,all,counts,offsets,MPI_DOUBLE,0,g->w->cart);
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
            double x=coordinate(i,M),y=coordinate(j,N);
            int inside=x>-1 && x<1 && y>-1 && y<1 && (x<0 || y<0);
            fprintf(f,"%d,%d,%.17g,%.17g,%.17g,%d\n",i,j,x,y,sin(x+y)+u[(size_t)i*(N+1)+j],inside);
        }
        if (ferror(f) || fclose(f)) fail("Could not write solution CSV");
        free(u);
    }
    free(local); free(all); free(data); free(counts); free(offsets);
}

// ==================== Local grid and GPU loops ====================

void check(cudaError_t code, int line) {
    if (code==cudaSuccess) return;
    fprintf(stderr,"CUDA line %d: %s\n",line,cudaGetErrorString(code));
    fail("GPU operation failed");
}
#define CK(call) check((call),__LINE__)

enum Loop { COEFF, START, STENCIL, UPDATE, DIR, RESIDUAL, STATS, PACK, UNPACK, REDUCE, NLOOP };
const char *names[]={"coefficients","initialize","stencil_dot","update","direction",
                     "true_residual","statistics","pack","unpack","reduce"};
struct Times {
    double loop[NLOOP],loops,halo,collective,h2d,d2h,init,solve,finish,total;
};
struct Device {
    int M,N,i0,j0,nx,ny,stride,n,blocks;
    double ax,ay,lam,penalty,weight;
    double *b,*diag,*x,*old,*r,*z,*p,*a,*partial,*values;
};
struct Run {
    Grid g;
    Device d;
    Times tm;
    double *ds,*dr,*hs,*hr;
    int count[4],offset[4],neighbour[4],faces;
    size_t bytes,totalMem;
    char name[256],bus[32];
    int device;
};
const int blockSize=256;

void end_loop(Run *u, int t, double start) {
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    double dt=timer()-start;
    u->tm.loop[t]+=dt;
    u->tm.loops+=dt;
}

__device__ double op(Device d, const double *x,int k) {
    return d.diag[k]*x[k]-d.ax*(x[k-d.stride]+x[k+d.stride])-d.ay*(x[k-1]+x[k+1]);
}

__device__ double combine(double a,double b,int field) {
    if (field==3) return fmin(a,b);
    if (field==4 || field==5) return fmax(a,b);
    return a+b;
}

__device__ double warp(double a,int f) {
    for (int step=16;step;step/=2) {
        double b=__shfl_down_sync(0xffffffffu,a,step);
        a=combine(a,b,f);
    }
    return a;
}

__device__ void emit(Device d,double a,int field) {
    a=warp(a,field);
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if ((tid&31)==0) d.partial[field*(d.blocks*8)+tid/32]=a;
}

__global__ void finish_sums(Device d,int stats) {
    int f=blockIdx.x;
    if (stats && f>0) f+=2;
    int n=d.blocks*8;
    double s=f==3?DBL_MAX:f==4?-DBL_MAX:0;
    for (int i=threadIdx.x;i<n;i+=32) s=combine(s,d.partial[f*n+i],f);
    s=warp(s,f);
    if (!threadIdx.x) d.values[blockIdx.x]=s;
}

__global__ void coefficients(Device d,int test) {
    for (int k=blockIdx.x*blockDim.x+threadIdx.x;k<d.n;k+=blockDim.x*gridDim.x) {
        int i=k/d.stride,j=k%d.stride;
        d.x[k]=d.old[k]=d.p[k]=0;
        if (!i || !j || i>d.nx || j>d.ny) continue;
        i+=d.i0-1; j+=d.j0-1;
        double theta=area_fraction(i,j,d.M,d.N);
        double v=sin(coordinate(i,d.M)+coordinate(j,d.N));
        d.b[k]=(test?2*v:theta)-d.lam*v;
        d.diag[k]=2*d.ax+2*d.ay+(1-theta)*d.penalty;
    }
}

__global__ void pcg_loop(Device d,int kind,double scale) {
    double s=0,v=0,w=0,lo=DBL_MAX,hi=-DBL_MAX,err=0;
    for (int k=blockIdx.x*blockDim.x+threadIdx.x;k<d.n;k+=blockDim.x*gridDim.x) {
        int i=k/d.stride,j=k%d.stride;
        if (!i || !j || i>d.nx || j>d.ny) continue;
        if (kind==START) {
            double b=scale==0?d.b[k]:d.r[k];
            d.r[k]=b;
            d.p[k]=b/d.diag[k];
            s+=b*d.p[k]; v+=b*b;
        } else if (kind==STENCIL) {
            double a=op(d,d.p,k);
            d.a[k]=a;
            s+=d.p[k]*a; v+=d.p[k]*d.p[k];
        } else if (kind==UPDATE) {
            double x=d.x[k], r=d.r[k]-scale*d.a[k];
            d.old[k]=x;
            x+=scale*d.p[k];
            d.x[k]=x; d.r[k]=r;
            double z=r/d.diag[k]; d.z[k]=z;
            s+=r*z; v+=r*r; w-=0.5*(d.b[k]+r)*x;
        } else if (kind==DIR) {
            d.p[k]=d.z[k]+scale*d.p[k];
        } else if (kind==RESIDUAL) {
            double a=op(d,d.x,k);
            double b=d.b[k],r=b-a;
            d.r[k]=r;
            s+=r*r; v+=d.x[k]*(0.5*a-b);
        } else {
            double x=coordinate(i+d.i0-1,d.M),y=coordinate(j+d.j0-1,d.N);
            double a=sin(x+y)+d.x[k];
            s+=a*a; lo=fmin(lo,a); hi=fmax(hi,a); err=fmax(err,fabs(d.x[k]));
        }
    }
    if (kind==DIR) return;
    emit(d,s,0);
    if (kind==STATS) { emit(d,lo,3); emit(d,hi,4); emit(d,err,5); }
    else {
        emit(d,v,1);
        if (kind==UPDATE) emit(d,w,2);
    }
}

__global__ void edge(Device d, double *x, double *buf, int side, int count, int put) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    int i=side<2?(side==0?1-put:d.nx+put):t+1;
    int j=side<2?t+1:(side==2?1-put:d.ny+put);
    int k=i*d.stride+j;
    if (put) x[k]=buf[t]; else buf[t]=x[k];
}

// ==================== Exchange ====================

void copy_data(Run *u,double *to,const double *from,size_t n,int to_gpu) {
    double start=timer();
    CK(cudaMemcpy(to,from,n*sizeof(double),to_gpu?cudaMemcpyHostToDevice:cudaMemcpyDeviceToHost));
    if (to_gpu) u->tm.h2d+=timer()-start;
    else u->tm.d2h+=timer()-start;
}

void transfer_edges(Run *u,double *x,int put) {
    double start=timer();
    for (int s=0;s<4;s++) if (u->count[s]) {
        double *p=(put?u->dr:u->ds)+u->offset[s];
        edge<<<(u->count[s]+255)/256,256>>>(u->d,x,p,s,u->count[s],put);
    }
    end_loop(u,put?UNPACK:PACK,start);
}

void exchange(Run *u,double *x) {
    if (!u->faces) return;
    transfer_edges(u,x,0);
    copy_data(u,u->hs,u->ds,u->faces,0);
    double start=timer();
    for (int side=0;side<4;side++) {
        int other=side^1;
        if (!u->count[side] && !u->count[other]) continue;
        MPI_Sendrecv(u->hs+u->offset[side],u->count[side],MPI_DOUBLE,u->neighbour[side],side,
                     u->hr+u->offset[other],u->count[other],MPI_DOUBLE,u->neighbour[other],side,
                     u->g.w->cart,MPI_STATUS_IGNORE);
    }
    u->tm.halo+=timer()-start;
    copy_data(u,u->dr,u->hr,u->faces,1);
    transfer_edges(u,x,1);
}

void calc(Run *u,int kind,double scale,double *v) {
    Device d=u->d;
    if (kind==STENCIL) exchange(u,d.p);
    if (kind==RESIDUAL) exchange(u,d.x);
    double start=timer();
    pcg_loop<<<d.blocks,blockSize>>>(d,kind,scale);
    end_loop(u,kind,start);
    if (kind==DIR) return;
    int n=kind==STATS?4:kind==UPDATE?3:2;
    start=timer();
    finish_sums<<<n,32>>>(d,kind==STATS);
    end_loop(u,REDUCE,start);
    copy_data(u,v,d.values,n,0);
    if (u->g.w->size>1) {
        start=timer();
        MPI_Comm comm=u->g.w->cart;
        if (kind==STATS) {
            MPI_Allreduce(MPI_IN_PLACE,v,1,MPI_DOUBLE,MPI_SUM,comm);
            MPI_Allreduce(MPI_IN_PLACE,v+1,1,MPI_DOUBLE,MPI_MIN,comm);
            MPI_Allreduce(MPI_IN_PLACE,v+2,2,MPI_DOUBLE,MPI_MAX,comm);
        } else MPI_Allreduce(MPI_IN_PLACE,v,n,MPI_DOUBLE,MPI_SUM,comm);
        u->tm.collective+=timer()-start;
    }
}
// ==================== Memory and iteration ====================

void reserve(Run *u,double **p,size_t n) {
    CK(cudaMalloc((void**)p,n*sizeof(double)));
    u->bytes+=n*sizeof(double);
}

void prepare(Params *o,World *w,Run *u) {
    MPI_Comm local;
    MPI_Comm_split_type(w->cart,MPI_COMM_TYPE_SHARED,w->rank,MPI_INFO_NULL,&local);
    int devices,localRank,localSize;
    MPI_Comm_rank(local,&localRank);
    MPI_Comm_size(local,&localSize);
    CK(cudaGetDeviceCount(&devices));
    if (devices<1 || (devices!=1 && localRank>=devices)) fail("Not enough visible GPUs");
    u->device=devices==1?0:localRank;
    CK(cudaDeviceGetPCIBusId(u->bus,sizeof(u->bus),u->device));
    char *ids=(char*)allocate(localSize,sizeof(u->bus));
    MPI_Allgather(u->bus,32,MPI_CHAR,ids,32,MPI_CHAR,local);
    for (int i=0;i<localRank;i++) if (!strcmp(ids+32*i,u->bus)) fail("Ranks share a GPU");
    free(ids);
    MPI_Comm_free(&local);
    CK(cudaSetDevice(u->device));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop,u->device));
    strcpy(u->name,prop.name);
    size_t available;
    CK(cudaMemGetInfo(&available,&u->totalMem));

    Device *d=&u->d;
    Grid *g=&u->g;
    g->o=o; g->w=w;
    d->M=o->M; d->N=o->N;
    d->i0=g->i0=cut(o->M,w->px,w->cx)+1;
    d->j0=g->j0=cut(o->N,w->py,w->cy)+1;
    d->nx=g->nx=cut(o->M,w->px,w->cx+1)-d->i0+1-(w->cx==w->px-1);
    d->ny=g->ny=cut(o->N,w->py,w->cy+1)-d->j0+1-(w->cy==w->py-1);
    d->stride=g->stride=d->ny+2;
    long long n=(d->nx+2LL)*d->stride;
    if (n>INT_MAX-1024*blockSize) fail("Local grid too large");
    d->n=(int)n; d->blocks=(d->n+blockSize-1)/blockSize;
    if (d->blocks>1024) d->blocks=1024;
    double hx=2.4/o->M,hy=2.4/o->N,h=fmax(hx,hy);
    double sx=sin(hx/2),sy=sin(hy/2),eps=h*h;
    d->weight=hx*hy; d->penalty=1/(eps*eps);
    d->ax=1/(hx*hx); d->ay=1/(hy*hy);
    d->lam=4*sx*sx*d->ax+4*sy*sy*d->ay;
    if (8*n*sizeof(double)>available) fail("Grid exceeds available GPU memory");
    reserve(u,&d->b,n); reserve(u,&d->diag,n);
    reserve(u,&d->x,n); reserve(u,&d->old,n);
    reserve(u,&d->r,n); reserve(u,&d->z,n);
    reserve(u,&d->p,n); reserve(u,&d->a,n);
    reserve(u,&d->partial,6*d->blocks*8); reserve(u,&d->values,4);

    u->neighbour[0]=w->left; u->neighbour[1]=w->right;
    u->neighbour[2]=w->down; u->neighbour[3]=w->up;
    for (int i=0;i<4;i++) {
        if (u->neighbour[i]!=MPI_PROC_NULL) {
            u->offset[i]=u->faces;
            u->count[i]=i<2?d->ny:d->nx;
            u->faces+=u->count[i];
        }
    }
    if (u->faces) {
        reserve(u,&u->ds,u->faces); reserve(u,&u->dr,u->faces);
        CK(cudaMallocHost((void**)&u->hs,u->faces*sizeof(double)));
        CK(cudaMallocHost((void**)&u->hr,u->faces*sizeof(double)));
    }
    double start=timer();
    coefficients<<<d->blocks,blockSize>>>(*d,o->test);
    end_loop(u,COEFF,start);
}

void release(Run *u) {
    Device *d=&u->d;
    CK(cudaFree(d->x)); CK(cudaFree(d->old)); CK(cudaFree(d->r)); CK(cudaFree(d->p));
    CK(cudaFree(d->z)); CK(cudaFree(d->a)); CK(cudaFree(d->b)); CK(cudaFree(d->diag));
    CK(cudaFree(d->partial)); CK(cudaFree(d->values));
    if (u->faces) {
        CK(cudaFree(u->ds)); CK(cudaFree(u->dr));
        CK(cudaFreeHost(u->hs)); CK(cudaFreeHost(u->hr));
    }
    CK(cudaDeviceReset());
}

void true_state(Run *u,Result *r) {
    double v[2];
    calc(u,RESIDUAL,0,v);
    r->residual=sqrt(v[0]*u->d.weight);
    r->energy=v[1]*u->d.weight;
}

void swap_vectors(Device *d) {
    double *p=d->x; d->x=d->old; d->old=p;
    p=d->r; d->r=d->z; d->z=p;
}

void solve(Run *u,Result *r) {
    Params *o=u->g.o;
    double v[4],weight=u->d.weight;
    calc(u,START,0,v);
    double rho=v[0]*weight,b2=v[1]*weight,prev=0;
    r->residual=sqrt(b2);
    save_step(r);
    if (!b2 && !o->steps) r->ok=1;
    for (int it=1;it<=o->max_iter && !r->ok;it++) {
        calc(u,STENCIL,0,v);
        double pa=v[0]*weight,pp=v[1]*weight;
        if (!(pa>0) || !(rho>0) || !isfinite(pa) || !isfinite(rho)) fail("Bad dot product");
        double alpha=rho/pa;
        calc(u,UPDATE,alpha,v);
        double next=v[0]*weight;
        r->it=it;
        r->update=fabs(alpha)*sqrt(pp); r->residual=sqrt(v[1]*weight);
        r->energy=v[2]*weight;
        if (!isfinite(r->energy) || !isfinite(r->residual) || !isfinite(r->update)) fail("Bad PCG state");
        double tol=128*DBL_EPSILON*(1+fabs(prev)+fabs(r->energy));
        if (r->energy>prev+tol) {
            true_state(u,r);
            double er=r->energy,rr=r->residual;
            swap_vectors(&u->d);
            true_state(u,r);
            if (er>r->energy+tol) {
                if (++r->restarts>20) fail("Too many energy restarts");
            } else {
                swap_vectors(&u->d);
                r->energy=er; r->residual=rr;
            }
            calc(u,START,1,v);
            rho=v[0]*weight;
            prev=r->energy; save_step(r);
            if (!rho && !o->steps) r->ok=1;
            continue;
        }
        prev=r->energy; save_step(r);
        if (!o->steps && (r->update<o->delta || next==0)) { r->ok=1; break; }
        calc(u,DIR,next/rho,v);
        rho=next;
    }
    true_state(u,r);
    r->relative=b2>0?r->residual/sqrt(b2):0;
}

void statistics(Run *u,Result *r) {
    double v[4];
    calc(u,STATS,0,v);
    r->norm=sqrt(v[0]*u->d.weight);
    r->min=v[1]; r->max=v[2]; r->error=v[3];
    Params *o=u->g.o;
    if (u->g.w->rank==0) {
        for (int axis=0;axis<2;axis++) {
            int n=axis?o->M:o->N;
            for (int i=0;i<=n;i++) for (int side=0;side<2;side++) {
                double val=sin(coordinate(i,n)+(side?pi_max:pi_min));
                r->min=fmin(r->min,val); r->max=fmax(r->max,val);
            }
        }
    }
    if (*o->solution) {
        r->x=(double*)allocate(u->d.n,sizeof(double));
        copy_data(u,r->x,u->d.x,u->d.n,0);
        write_solution(&u->g,r);
        free(r->x);
    }
    if (*o->history && u->g.w->rank==0) {
        FILE *f=fopen(o->history,"w");
        if (!f) fail("Cannot open history");
        fprintf(f,"iteration,update_norm,residual_l2,energy\n");
        for (int j=0;j<r->steps;j++) {
            Step *s=r->hist+j;
            fprintf(f,"%d,%.17g,%.17g,%.17g\n",s->it,s->update,s->residual,s->energy);
        }
        if (ferror(f) || fclose(f)) fail("Cannot write history");
        free(r->hist);
    }
}
// ==================== Output ====================

void print_result(FILE *f,Run *u,Result *r,const char *ids,const unsigned long long *memory) {
    World *w=u->g.w;
    Params *o=u->g.o;
    Times &t=u->tm;
    double hx=2.4/o->M,hy=2.4/o->N,h=fmax(hx,hy);
    fprintf(f,"{\n  \"mode\": \"mpi_cuda\", \"M\": %d, \"N\": %d,\n",o->M,o->N);
    fprintf(f,"  \"pi_bounds\": {\"x\":[-1.2,1.2],\"y\":[-1.2,1.2]},\n");
    fprintf(f,"  \"hx\": %.17g, \"hy\": %.17g, \"epsilon\": %.17g, \"delta\": %.17g,\n",hx,hy,h*h,o->delta);
    fprintf(f,"  \"ranks\": %d, \"threads\": 1, \"px\": %d, \"py\": %d,\n",w->size,w->px,w->py);
    fprintf(f,"  \"iterations\": %d, \"steps_requested\": %d, \"restarts\": %d,\n",r->it,o->steps,r->restarts);
    fprintf(f,"  \"converged\": %s, \"test_manufactured\": %s,\n",r->ok?"true":"false",o->test?"true":"false");
    if (o->test) fprintf(f,"  \"max_manufactured_error\": %.17g,\n",r->error);
    fprintf(f,"  \"update_norm\": %.17g, \"residual_l2\": %.17g, \"residual_rel\": %.17g,\n",r->update,r->residual,r->relative);
    fprintf(f,"  \"energy\": %.17g, \"solution_l2\": %.17g, \"solution_min\": %.17g, \"solution_max\": %.17g,\n",r->energy,r->norm,r->min,r->max);
    fprintf(f,"  \"total_seconds\": %.17g, \"init_seconds\": %.17g, \"solve_seconds\": %.17g, \"finish_seconds\": %.17g,\n",t.total,t.init,t.solve,t.finish);
    fprintf(f,"  \"loops_seconds\": %.17g, \"halo_seconds\": %.17g, \"collective_seconds\": %.17g,\n",t.loops,t.halo,t.collective);
    fprintf(f,"  \"h2d_seconds\": %.17g, \"d2h_seconds\": %.17g,\n",t.h2d,t.d2h);
    fprintf(f,"  \"loops\": {");
    for (int j=0;j<NLOOP;j++) fprintf(f,"%s\"%s\": %.17g",j?", ":"",names[j],t.loop[j]);
    fprintf(f,"},\n  \"device_name\": \"%s\", \"device_ids\": [",u->name);
    for (int j=0;j<w->size;j++) fprintf(f,"%s\"%s\"",j?", ":"",ids+32*j);
    fprintf(f,"],\n  \"gpu_bytes_by_rank\": [");
    unsigned long long peak=0;
    for (int j=0;j<w->size;j++) {
        if (memory[j]>peak) peak=memory[j];
        fprintf(f,"%s%llu",j?", ":"",memory[j]);
    }
    fprintf(f,"], \"gpu_bytes\": %llu, \"gpu_total_bytes\": %llu,\n",peak,(unsigned long long)u->totalMem);
    char host[256]={0}; gethostname(host,sizeof(host)-1);
    fprintf(f,"  \"hostname\": \"%s\", \"compiler\": \"%s\"\n}\n",host,__VERSION__);
}

int main(int argc,char **argv) {
    double start=timer();
    MPI_Init(&argc,&argv);
    Params o;
    read_args(argc,argv,&o);
    World w;
    make_world(&o,&w);
    if (o.help) {
        if (!w.rank) printf("solver_mpi_cuda --M M --N N [--delta D] [--max-iter K | --steps K] [--px X --py Y] [--test-manufactured] [--solution file] [--history file] [--output file]\n");
        MPI_Comm_free(&w.cart); MPI_Finalize(); return 0;
    }
    Run u={};
    Result r={};
    prepare(&o,&w,&u);
    char *ids=(char*)allocate(w.size,32);
    unsigned long long bytes=u.bytes;
    unsigned long long *memory=(unsigned long long*)allocate(w.size,sizeof(bytes));
    MPI_Gather(u.bus,32,MPI_CHAR,ids,32,MPI_CHAR,0,w.cart);
    MPI_Gather(&bytes,1,MPI_UNSIGNED_LONG_LONG,memory,1,MPI_UNSIGNED_LONG_LONG,0,w.cart);
    if (*o.history && !w.rank) r.hist=(Step*)allocate((size_t)o.max_iter+1,sizeof(Step));
    MPI_Barrier(w.cart);
    double begin=timer();
    u.tm.init=begin-start;
    solve(&u,&r);
    double end=timer();
    u.tm.solve=end-begin;
    statistics(&u,&r);
    release(&u);
    MPI_Comm_free(&w.cart);
    double stamp=timer();
    u.tm.finish=stamp-end; u.tm.total=stamp-start;
    double phases[]={u.tm.loops,u.tm.halo,u.tm.collective,u.tm.h2d,u.tm.d2h,
                     u.tm.init,u.tm.solve,u.tm.finish,u.tm.total};
    MPI_Allreduce(MPI_IN_PLACE,phases,9,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE,u.tm.loop,NLOOP,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
    MPI_Finalize();
    if (!w.rank) {
        double now=timer();
        u.tm.loops=phases[0]; u.tm.halo=phases[1]; u.tm.collective=phases[2];
        u.tm.h2d=phases[3]; u.tm.d2h=phases[4];
        u.tm.init=phases[5]; u.tm.solve=phases[6];
        u.tm.finish=fmax(phases[7],now-end); u.tm.total=fmax(phases[8],now-start);
        print_result(stdout,&u,&r,ids,memory);
        if (*o.output) {
            FILE *f=fopen(o.output,"w");
            if (!f) fail("Cannot open JSON");
            print_result(f,&u,&r,ids,memory);
            if (ferror(f) || fclose(f)) fail("Could not write JSON");
        }
    }
    free(ids); free(memory);
    return (o.steps?r.it==o.steps:r.ok)?0:2;
}
