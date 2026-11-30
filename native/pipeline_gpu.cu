// Resident image operations. NVRTC compiles this as CUDA C++20 for the device
// in the current worker. No host callbacks or device-specific warp assumptions.
// NVRTC supplies device math intrinsics; it need not find host C headers.
constexpr int INT_MAX = 2147483647;
#define INFINITY (__longlong_as_double(0x7ff0000000000000ULL))

struct BlendGpuWork {
    BlendStamp stamp;
    BlendFit fit, single;
    BlendProposal proposal;
    double jac[256*9], residual[256], sums[256], terms[90], normal[81], gradient[9];
    int active;
};

__device__ void blend_gpu_fit(BlendGpuWork& work) {
    int t=threadIdx.x,lane=t&31,warp=t>>5;
    for(int iteration=0;iteration<64;++iteration) {
        int n=work.fit.parameters;
        if(work.fit.done) break;
        double j[9]={},r=0;
        if(t<work.stamp.width*work.stamp.height && work.stamp.use[t]) {
            r=(blend_model(work.fit.p,n,t%work.stamp.width,t/work.stamp.width,j)-work.stamp.value[t])/work.stamp.noise;
            for(int k=0;k<n;++k)j[k]/=work.stamp.noise;
        }
        for(int k=0;k<n;++k)work.jac[t*9+k]=j[k];
        work.residual[t]=r;work.sums[t]=r*r;
        __syncthreads();
        for(int c=warp;c<n*n+n;c+=8) {
            double total=0;
            for(int p=lane;p<256;p+=32) {
                if(c<n*n) total+=work.jac[p*9+c/n]*work.jac[p*9+c%n];
                else total+=work.jac[p*9+c-n*n]*work.residual[p];
            }
            for(int s=16;s;s>>=1)total+=__shfl_down_sync(0xffffffffu,total,s);
            if(!lane)work.terms[c]=total;
        }
        for(int s=128;s;s>>=1){if(t<s)work.sums[t]+=work.sums[t+s];__syncthreads();}
        if(!t) {
            for(int a=0;a<n;++a){work.gradient[a]=work.terms[n*n+a];for(int b=0;b<n;++b)work.normal[a*9+b]=work.terms[a*n+b];}
            blend_step(work.fit,work.stamp,work.normal,work.gradient,work.sums[0]);
        }
        __syncthreads();
        if(!work.fit.valid)break;
        r=0;
        if(t<work.stamp.width*work.stamp.height && work.stamp.use[t])
            r=(blend_model(work.fit.trial,n,t%work.stamp.width,t/work.stamp.width,j)-work.stamp.value[t])/work.stamp.noise;
        work.sums[t]=r*r;__syncthreads();
        for(int s=128;s;s>>=1){if(t<s)work.sums[t]+=work.sums[t+s];__syncthreads();}
        if(!t)blend_finish(work.fit,work.sums[0]);
        __syncthreads();
    }
    if(!t && !work.fit.done)work.fit.valid=0;
    __syncthreads();
}

extern "C" __global__ void init_blend_boxes(int* boxes,int n,int h,int w) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p<=n){boxes[p*4]=w;boxes[p*4+1]=h;boxes[p*4+2]=-1;boxes[p*4+3]=-1;}
}
extern "C" __global__ void blend_boxes(const int* parents,int* boxes,int n,int w) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n || !parents[p])return;
    int* b=boxes+parents[p]*4;int y=p/w,x=p%w;
    atomicMin(b,x);atomicMin(b+1,y);atomicMax(b+2,x);atomicMax(b+3,y);
}
extern "C" __global__ void refine_pairs(const float* residual,const bool* valid,
    const int* raw_parents,const int* boxes,const long long* areas,const long long* marker_counts,
    const double* noise,signed char* status,double* models,int* markers,int h,int w,int min_area,int separation) {
    int parent=blockIdx.x+1,t=threadIdx.x;const int* b=boxes+parent*4;
    int x0=b[0]-2,y0=b[1]-2,ww=b[2]-b[0]+5,hh=b[3]-b[1]+5;
    if(marker_counts[parent]!=1 || areas[parent]<max(10,2*min_area) || *noise<=0 ||
       x0<0 || y0<0 || x0+ww>w || y0+hh>h || ww>16 || hh>16)return;
    __shared__ BlendGpuWork work;
    int pixels=ww*hh;bool observed=false;
    if(t<pixels){int p=(y0+t/ww)*w+x0+t%ww;observed=valid[p];
        work.stamp.value[t]=residual[p];work.stamp.own[t]=raw_parents[p]==parent;
        work.stamp.use[t]=observed && (raw_parents[p]==0 || raw_parents[p]==parent);}
    int coverage=__syncthreads_count(observed);
    if(coverage*10<pixels*9)return;
    if(!t){work.stamp.x0=x0;work.stamp.y0=y0;work.stamp.width=ww;work.stamp.height=hh;work.stamp.noise=*noise;
        work.active=blend_seed(work.stamp,work.fit);if(work.active)status[parent]=-1;}
    __syncthreads();if(!work.active)return;
    blend_gpu_fit(work);
    if(!t){work.single=work.fit;work.active=work.single.valid && work.single.done && blend_second(work.stamp,work.single,separation,work.fit);}
    __syncthreads();if(!work.active)return;
    blend_gpu_fit(work);
    if(!t && blend_proposal(work.stamp,work.single,work.fit,separation,min_area,work.proposal)) {
        status[parent]=1;
        for(int j=0;j<8;++j)models[parent*8+j]=work.proposal.component[j];
        for(int j=0;j<2;++j){int q=work.proposal.marker[j];markers[parent*2+j]=(y0+q/ww)*w+x0+q%ww;}
    }
}
extern "C" __global__ void apply_blend_labels(int* labels,const int* parents,
    const signed char* status,const double* models,const int* first,const int* second,int n,int w) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n || status[parents[p]]!=1)return;
    int parent=parents[p];const double* m=models+parent*8;double z[2];
    for(int c=0;c<2;++c){double dx=p%w-m[c*4+1],dy=p/w-m[c*4+2],s=m[c*4+3];z[c]=m[c*4]*exp(-(dx*dx+dy*dy)/(2*s*s));}
    labels[p]=z[1]>z[0]?second[parent]:first[parent];
}
extern "C" __global__ void apply_blend_centers(double* rows,const long long* peaks,
    const int* parents,const signed char* status,const double* models,const int* first,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;int parent=parents[peaks[i]];if(status[parent]!=1)return;
    int child=i+1==first[parent]?0:1;
    rows[i*8]=models[parent*8+child*4+1];rows[i*8+1]=models[parent*8+child*4+2];
}

// Exact global order statistics. Each radix pass narrows the two middle
// ranks without sorting or copying the image. Histograms and rank state stay
// on device; signed IEEE-754 keys preserve every bit of the original doubles.
extern "C" __global__ void median_histogram(const double* samples,
    unsigned* partial, const unsigned long long* state, int n, int shift) {
    __shared__ unsigned counts[512];
    int t = threadIdx.x, lane = t & 31;
    counts[t] = counts[t+256] = 0;
    __syncthreads();
    unsigned long long p0 = shift == 56 ? 0 : state[0];
    unsigned long long p1 = shift == 56 ? 0 : state[1];
    unsigned long long mask = shift == 56 ? 0 : ~0ULL << (shift+8);
    for (int base = blockIdx.x*256; base < n; base += gridDim.x*256) {
        int i = base+t;
        bool live = i < n;
        unsigned long long bits = live ? __double_as_longlong(samples[i]) : 0;
        unsigned long long key = bits & 0x8000000000000000ULL ? ~bits : bits ^ 0x8000000000000000ULL;
        unsigned bin = (key >> shift) & 255;
        bool keep = live && (key & mask) == p0;
        unsigned members = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            unsigned group = __match_any_sync(members, bin);
            if (lane == __ffs(group)-1) atomicAdd(counts+bin, __popc(group));
        }
        if (p0 != p1) {
            keep = live && (key & mask) == p1;
            members = __ballot_sync(0xffffffffu, keep);
            if (keep) {
                unsigned group = __match_any_sync(members, bin);
                if (lane == __ffs(group)-1) atomicAdd(counts+256+bin, __popc(group));
            }
        }
    }
    __syncthreads();
    partial[blockIdx.x*512+t] = counts[t];
    partial[blockIdx.x*512+t+256] = counts[t+256];
}

extern "C" __global__ void median_select(const unsigned* partial,
    unsigned long long* state, double* result, int blocks, int n, int shift) {
    __shared__ unsigned counts[2048];
    __shared__ unsigned warp_totals[16];
    int t = threadIdx.x, bin = t & 255, part = t >> 8;
    unsigned a = 0, b = 0;
    for (int block = part; block < blocks; block += 4) {
        a += partial[block*512+bin];
        b += partial[block*512+bin+256];
    }
    counts[part*512+bin] = a; counts[part*512+bin+256] = b;
    __syncthreads();
    if (t < 256) {
        a = counts[t]+counts[512+t]+counts[1024+t]+counts[1536+t];
        b = counts[t+256]+counts[768+t]+counts[1280+t]+counts[1792+t];
        int lane = t & 31, warp = t >> 5;
        for (int offset = 1; offset < 32; offset <<= 1) {
            unsigned va = __shfl_up_sync(0xffffffffu, a, offset);
            unsigned vb = __shfl_up_sync(0xffffffffu, b, offset);
            if (lane >= offset) { a += va; b += vb; }
        }
        if (lane == 31) { warp_totals[warp] = a; warp_totals[warp+8] = b; }
        counts[t] = a; counts[t+256] = b;
    }
    __syncthreads();
    if (t < 256) {
        for (int warp = 0; warp < t/32; ++warp) {
            counts[t] += warp_totals[warp];
            counts[t+256] += warp_totals[warp+8];
        }
    }
    __syncthreads();
    if (t) return;
    unsigned long long p0 = shift == 56 ? 0 : state[0];
    unsigned long long p1 = shift == 56 ? 0 : state[1];
    bool common = p0 == p1;
    for (int rank = 0; rank < 2; ++rank) {
        unsigned long long remaining = shift == 56 ? (n-1+rank)/2 : state[rank+2];
        int start = rank && !common ? 256 : 0;
        int lo = 0, hi = 256;
        while (lo < hi) {
            int mid = (lo+hi)/2;
            if (counts[start+mid] > remaining) hi = mid;
            else lo = mid+1;
        }
        state[rank] = (rank ? p1 : p0) | ((unsigned long long)lo << shift);
        state[rank+2] = remaining-(lo ? counts[start+lo-1] : 0);
    }
    if (!shift) {
        unsigned long long lo = state[0], hi = state[1], sign = 0x8000000000000000ULL;
        double lower = __longlong_as_double(lo & sign ? lo ^ sign : ~lo);
        double upper = __longlong_as_double(hi & sign ? hi ^ sign : ~hi);
        *result = n & 1 ? lower : (lower+upper)*.5;
    }
}

// The distances on either side of a sorted row's median are ordered when
// traversed away from the center. Select their kth merged value exactly.
__device__ double deviation_rank(const double* row, int lo, int hi,
                                double center, int rank) {
    int left = (hi-lo)/2, right = hi-lo-left, split = lo+left;
    int count = rank+1, low = max(0, count-right), high = min(count, left);
    for (;;) {
        int i = (low+high)/2, j = count-i;
        double a = i ? fabs(row[split-i]-center) : -INFINITY;
        double b = j ? fabs(row[split+j-1]-center) : -INFINITY;
        double next_a = i < left ? fabs(row[split-i-1]-center) : INFINITY;
        double next_b = j < right ? fabs(row[split+j]-center) : INFINITY;
        if (a > next_b) high = i-1;
        else if (b > next_a) low = i+1;
        else return fmax(a, b);
    }
}

__device__ double clipped_row_median(const double* row, int width) {
    int lo = 0, hi = width;
    while (lo < hi) {
        int mid = lo+(hi-lo)/2;
        if (isfinite(row[mid])) lo = mid+1;
        else hi = mid;
    }
    hi = lo; lo = 0;
    if (!hi) {
        return __longlong_as_double(0x7ff8000000000000ULL);
    }
    for (int iteration = 0; ; ++iteration) {
        int count = hi-lo, split = lo+count/2;
        double center = (row[lo+(count-1)/2]+row[split])*.5;
        double lower = deviation_rank(row, lo, hi, center, (count-1)/2);
        double upper = count%2 ? lower : deviation_rank(row, lo, hi, center, count/2);
        double noise = ((lower+upper)*.5)*1.4826;
        if (noise == 0. || iteration == 5) {
            return center;
        }
        // Preserve the original absolute-difference predicate at roundoff ties.
        int a = lo, b = split;
        while (a < b) {
            int mid = a+(b-a)/2;
            if (fabs(row[mid]-center) <= 3.*noise) b = mid;
            else a = mid+1;
        }
        int next_lo = a;
        a = split; b = hi;
        while (a < b) {
            int mid = a+(b-a)/2;
            if (fabs(row[mid]-center) <= 3.*noise) a = mid+1;
            else b = mid;
        }
        if (next_lo == lo && a == hi) {
            return center;
        }
        lo = next_lo; hi = a;
    }
}

extern "C" __global__ void clipped_mesh_medians(const double* samples,
                                                double* result, int width) {
    if (!threadIdx.x)
        result[blockIdx.x] = clipped_row_median(samples + (long long)blockIdx.x*width, width);
}

// Each mesh fits in shared memory. Sort it independently and keep clipping
// local, avoiding the generic sort's row keys and intermediate global merges.
// Monotonic IEEE-754 keys use integer comparisons without changing any sample
// bits. Restore doubles before the existing median/MAD arithmetic.
extern "C" __global__ void sort_clipped_mesh_medians(const double* samples,
    double* result, int width, int padded) {
    extern __shared__ unsigned long long keys[];
    int t = threadIdx.x;
    constexpr unsigned long long sign = 0x8000000000000000ULL;
    for (int p = t; p < padded; p += blockDim.x) {
        double value = p < width ? samples[(long long)blockIdx.x*width+p] : INFINITY;
        unsigned long long bits = __double_as_longlong(value);
        keys[p] = bits & sign ? ~bits : bits ^ sign;
    }
    __syncthreads();
    for (int size = 2; size <= padded; size <<= 1) {
        int stride = size >> 1;
        for (; stride >= 32; stride >>= 1) {
            for (int p = t; p < padded; p += blockDim.x) {
                int q = p ^ stride;
                if (q > p) {
                    unsigned long long a = keys[p], b = keys[q];
                    if ((a > b) == ((p & size) == 0)) {
                        keys[p] = b; keys[q] = a;
                    }
                }
            }
            __syncthreads();
        }
        // The remaining partners share a warp. Keep each group in registers
        // instead of exchanging it through shared memory at every stride.
        for (int p = t; p < padded; p += blockDim.x) {
            unsigned long long value = keys[p];
            unsigned mask = __activemask();
            for (int step = stride; step; step >>= 1) {
                unsigned long long other = __shfl_xor_sync(mask, value, step);
                bool lower = ((p & step) == 0) == ((p & size) == 0);
                if (lower ? value > other : value < other) value = other;
            }
            keys[p] = value;
        }
        __syncthreads();
    }
    double* row = reinterpret_cast<double*>(keys);
    for (int p = t; p < padded; p += blockDim.x) {
        unsigned long long key = keys[p];
        row[p] = __longlong_as_double(key & sign ? key ^ sign : ~key);
    }
    __syncthreads();
    if (!t) result[blockIdx.x] = clipped_row_median(row, width);
}

// Exact radius-eight disk dilation, including zero padding outside the image.
// Ballot-pack a 32x8 output tile and its halo once; each lane then checks disk
// row intervals in those shared bitsets instead of loading 197 neighbors.
extern "C" __global__ void dilate_disk8(const bool* seed, const bool* valid,
                                       bool* output, int h, int w) {
    __shared__ unsigned packed[24][3];
    int lane = threadIdx.x, warp = threadIdx.y;
    for (int row = warp; row < 24; row += 8) {
        int y = blockIdx.y*8 + row - 8;
        for (int word = 0; word < 3; ++word) {
            int x = blockIdx.x*32 + lane + (word-1)*32;
            bool value = y >= 0 && y < h && x >= 0 && x < w && seed[y*w+x];
            unsigned bits = __ballot_sync(0xffffffffu, value);
            if (!lane) packed[row][word] = bits;
        }
    }
    __syncthreads();
    const int radii[17] = {0,3,5,6,6,7,7,7,8,7,7,7,6,6,5,3,0};
    bool found = false;
    #pragma unroll
    for (int dy = 0; dy < 17; ++dy) {
        int r = radii[dy], row = warp+dy;
        unsigned long long bits = lane < 8
            ? ((unsigned long long)packed[row][1] << 32) | packed[row][0]
            : ((unsigned long long)packed[row][2] << 32) | packed[row][1];
        int offset = lane + (lane < 8 ? 32 : 0) - r;
        found |= ((bits >> offset) & ((1u << (2*r+1))-1)) != 0;
    }
    int y = blockIdx.y*8 + warp, x = blockIdx.x*32 + lane;
    if (y < h && x < w) output[y*w+x] = found && valid[y*w+x];
}

extern "C" __global__ void fill_mesh(double* mesh, const bool* measured,
    const int* order, const double* cx, const double* cy, int nx, int ny,
    int accepted, int box, int* error) {
    int p = blockIdx.x * blockDim.x + threadIdx.x, n = nx * ny;
    if (p >= n || measured[p]) return;
    int axes[2], dim = 1;
    if (nx > 1) axes[dim++ - 1] = 0;
    if (ny > 1) axes[dim++ - 1] = 1;
    int neighbors = min(8, accepted);
    for (;;) {
        double a[3][3] = {}, b[3] = {};
        for (int k = 0; k < neighbors; ++k) {
            int q = order[p * n + k];
            double dx = (cx[q % nx] - cx[p % nx]) / box;
            double dy = (cy[q / nx] - cy[p / nx]) / box;
            double d = dx * dx + dy * dy, v[3] = {1., 0., 0.};
            for (int j = 1; j < dim; ++j) v[j] = axes[j-1] == 0 ? dx : dy;
            double w = 1. / fmax(d, 1e-12);
            for (int r = 0; r < dim; ++r) {
                b[r] += w * v[r] * mesh[q];
                for (int c = 0; c < dim; ++c) a[r][c] += w * v[r] * v[c];
            }
        }
        double scale = 0.;
        for (int r = 0; r < dim; ++r)
            for (int c = 0; c < dim; ++c) scale = fmax(scale, fabs(a[r][c]));
        bool ok = true;
        for (int c = 0; c < dim; ++c) {
            int pivot = c;
            for (int r = c+1; r < dim; ++r)
                if (fabs(a[r][c]) > fabs(a[pivot][c])) pivot = r;
            if (fabs(a[pivot][c]) <= 1e-12 * scale) { ok = false; break; }
            for (int j = 0; j < dim; ++j) {
                double t = a[c][j]; a[c][j] = a[pivot][j]; a[pivot][j] = t;
            }
            double t = b[c]; b[c] = b[pivot]; b[pivot] = t;
            double divisor = a[c][c];
            for (int j = 0; j < dim; ++j) a[c][j] /= divisor;
            b[c] /= divisor;
            for (int r = 0; r < dim; ++r) if (r != c) {
                double factor = a[r][c];
                for (int j = 0; j < dim; ++j) a[r][j] -= factor * a[c][j];
                b[r] -= factor * b[c];
            }
        }
        if (ok) { mesh[p] = b[0]; return; }
        if (neighbors == accepted) { atomicExch(error, 1); return; }
        neighbors = min(2 * neighbors, accepted);
    }
}

// Eight local Jacobi steps per active 32x8 tile. Global iterations revisit
// changed tiles and their neighbors. Every update is monotone; convergence
// gives the same result regardless of block execution order.
extern "C" __global__ void reconstruct(const double* input, double* output,
    const double* mask, const int* labels, int h, int w, int mode,
    const int* active, int* next_active) {
    int bx = blockIdx.x, by = blockIdx.y, tilesx = gridDim.x;
    if (!active[by * tilesx + bx]) return;
    int y = by*8 + threadIdx.y, x = bx*32 + threadIdx.x;
    bool inside = y < h && x < w;
    // Label-zero pixels never change, and both seed buffers initially agree.
    // Skip empty parent tiles before loading their halos or doing local steps.
    if (!__syncthreads_or(inside && labels[y*w+x])) return;
    constexpr int stride = 34, shared_n = 340;
    __shared__ double a[shared_n], b[shared_n];
    __shared__ int lab[shared_n];
    __shared__ int changed;
    int t = threadIdx.y * 32 + threadIdx.x;
    for (int k = t; k < shared_n; k += 256) {
        int y = by*8 + k/stride - 1, x = bx*32 + k%stride - 1;
        bool inside = y >= 0 && y < h && x >= 0 && x < w;
        lab[k] = inside ? labels[y*w+x] : 0;
        a[k] = b[k] = inside ? input[y*w+x] : 0.;
    }
    if (!t) changed = 0;
    __syncthreads();
    int k = (threadIdx.y+1)*stride + threadIdx.x+1;
    double original = a[k];
    double* current = a;
    double* next = b;
    for (int step = 0; step < 8; ++step) {
        double value = current[k];
        if (inside && lab[k]) {
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) if (dy || dx) {
                    int q = k + dy*stride + dx;
                    if (lab[q] != lab[k]) continue;
                    if (mode == 0) value = fmax(value, current[q]);
                    else if (mode == 1) value = fmin(value, current[q]);
                    else {
                        int gy = y+dy, gx = x+dx;
                        if (mask[gy*w+gx] == mask[y*w+x]) value = fmin(value, current[q]+1.);
                    }
                }
            if (mode == 0) value = fmin(mask[y*w+x], value);
            if (mode == 1) value = fmax(mask[y*w+x], value);
        }
        next[k] = value;
        __syncthreads();
        double* swap = current; current = next; next = swap;
    }
    if (inside) {
        output[y*w+x] = current[k];
        if (current[k] != original) atomicExch(&changed, 1);
    }
    __syncthreads();
    if (!t && changed) {
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                int yy = by+dy, xx = bx+dx;
                if (yy >= 0 && yy < gridDim.y && xx >= 0 && xx < tilesx)
                    atomicExch(next_active + yy*tilesx+xx, 1);
            }
    }
}

extern "C" __global__ void choose_peaks(const long long* pixels, const int* parent,
    const int* starts, const int* state, int* winner, int n, int w, int separation) {
    int i = (blockIdx.x*blockDim.x + threadIdx.x)/32, lane = threadIdx.x & 31;
    if (i >= n) return;
    if (!lane) winner[i] = 0;
    if (state[i]) return;
    int p = pixels[i], y = p/w, x = p%w;
    for (int base = starts[parent[i]]; base < i; base += 32) {
        int j = base+lane;
        bool nearby = false;
        if (j < i && !state[j]) {
            int q = pixels[j];
            long long dy = y-q/w, dx = x-q%w;
            nearby = dy*dy+dx*dx < (long long)separation*separation;
        }
        if (__any_sync(0xffffffffu, nearby)) return;
    }
    if (!lane) winner[i] = 1;
}
extern "C" __global__ void suppress_peaks(const long long* pixels, const int* parent,
    const int* starts, int* state, const int* winner, int n, int w, int separation) {
    int i = (blockIdx.x*blockDim.x + threadIdx.x)/32, lane = threadIdx.x & 31;
    if (i >= n) return;
    int previous = __shfl_sync(0xffffffffu, lane ? 0 : state[i], 0);
    if (previous) return;
    if (winner[i]) { if (!lane) state[i] = 1; return; }
    int p = pixels[i], y = p/w, x = p%w;
    for (int base = starts[parent[i]]; base < i; base += 32) {
        int j = base+lane;
        bool nearby = false;
        if (j < i && winner[j]) {
            int q = pixels[j];
            long long dy = y-q/w, dx = x-q%w;
            nearby = dy*dy+dx*dx < (long long)separation*separation;
        }
        if (__any_sync(0xffffffffu, nearby)) {
            if (!lane) state[i] = -1;
            return;
        }
    }
}

extern "C" __global__ void descent(const double* height, const int* labels,
    const bool* markers, int* successor, double* distance, int h, int w) {
    int p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= h*w) return;
    successor[p] = p;
    distance[p] = 0.;
    if (!labels[p] || markers[p]) return;
    int y = p/w, x = p%w, best = p;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) if (dy || dx) {
            int yy=y+dy, xx=x+dx, q=yy*w+xx;
            if (yy < 0 || yy >= h || xx < 0 || xx >= w || labels[q] != labels[p]) continue;
            if (height[q] < height[best] || (height[q] == height[best] && height[q] < height[p] && q < best)) best = q;
        }
    successor[p] = best;
    if (best == p) distance[p] = INFINITY;
}
extern "C" __global__ void plateau_paths(const double* height, const double* distance,
    const int* labels, int* successor, int h, int w) {
    int p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= h*w || !labels[p] || distance[p] == 0.) return;
    int y=p/w, x=p%w, best=INT_MAX;
    for (int dy=-1; dy<=1; ++dy)
        for (int dx=-1; dx<=1; ++dx) if (dy || dx) {
            int yy=y+dy, xx=x+dx, q=yy*w+xx;
            if (yy>=0 && yy<h && xx>=0 && xx<w && labels[q]==labels[p]
                && height[q]==height[p] && distance[q]+1.==distance[p]) best=min(best,q);
        }
    if (best != INT_MAX) successor[p]=best;
}
extern "C" __global__ void jump(const int* input, int* output,
                                const long long* active, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        long long p=active[i];
        output[p]=input[input[p]];
    }
}

// Stable label/raster gathering plus a fixed tree per source avoids unordered
// floating-point atomics. Flux uses the full basin; split centroids use only
// its peak-centered window, exactly as the CPU definition does.
extern "C" __global__ void measure(const float* residual, const long long* pixels,
    const long long* starts, const long long* peaks, const bool* split,
    double* rows, int w, int radius) {
    int label=blockIdx.x, t=threadIdx.x;
    long long start=starts[label], end=starts[label+1], peak=peaks[label];
    int px=peak%w, py=peak/w;
    double v[8]={};
    int xmin=INT_MAX, ymin=INT_MAX, xmax=-1, ymax=-1;
    for (long long i=start+t; i<end; i+=256) {
        long long p=pixels[i]; int x=p%w, y=p/w;
        xmin=min(xmin,x); ymin=min(ymin,y); xmax=max(xmax,x); ymax=max(ymax,y);
        double raw=residual[p]; v[0]+=raw;
        if (!split[label] || (abs(x-px)<=radius && abs(y-py)<=radius)) {
            double weight=fmax(raw,0.);
            v[1]+=weight; v[2]+=weight*x; v[3]+=weight*y;
            v[4]+=x; v[5]+=y; v[6]+=1.;
        }
    }
    __shared__ double sums[7][256];
    __shared__ int boxes[4][256];
    for (int j=0;j<7;++j) sums[j][t]=v[j];
    boxes[0][t]=xmin; boxes[1][t]=ymin; boxes[2][t]=xmax; boxes[3][t]=ymax;
    __syncthreads();
    for (int s=128;s;s/=2) {
        if(t<s) {
            for(int j=0;j<7;++j) sums[j][t]+=sums[j][t+s];
            boxes[0][t]=min(boxes[0][t],boxes[0][t+s]);
            boxes[1][t]=min(boxes[1][t],boxes[1][t+s]);
            boxes[2][t]=max(boxes[2][t],boxes[2][t+s]);
            boxes[3][t]=max(boxes[3][t],boxes[3][t+s]);
        }
        __syncthreads();
    }
    if(!t) {
        rows[label*8]=sums[1][0]>0 ? sums[2][0]/sums[1][0] : sums[4][0]/sums[6][0];
        rows[label*8+1]=sums[1][0]>0 ? sums[3][0]/sums[1][0] : sums[5][0]/sums[6][0];
        for(int j=0;j<4;++j) rows[label*8+2+j]=boxes[j][0];
        rows[label*8+6]=end-start; rows[label*8+7]=sums[0][0];
    }
}
