#ifndef ASTRO_BLEND_FIT_HPP
#define ASTRO_BLEND_FIT_HPP
#ifdef __CUDACC_RTC__
#define BF_FN __device__ __forceinline__
#else
#include <cmath>
using std::isfinite;
#define BF_FN inline
#endif

// Shared CPU/CUDA model and bounded optimizer. Observations are the original
// background-subtracted pixels; fitted amplitudes never replace catalog flux.
struct BlendStamp {
    double value[256];
    unsigned char use[256], own[256];
    int width, height, x0, y0;
    double noise, peak;
    int brightest;
};
struct BlendFit {
    double p[9], trial[9], damping, cost;
    int parameters, done, valid;
};
struct BlendProposal { double component[8]; int marker[2]; };

BF_FN double blend_model(const double* p, int n, double x, double y, double* jac) {
    for (int j=0;j<n;++j) jac[j]=0;
    double value=p[n-1];
    if(n==7) {
        double c=cos(p[5]), s=sin(p[5]), dx=x-p[1], dy=y-p[2];
        double u=c*dx+s*dy, v=-s*dx+c*dy, sx=p[3], sy=p[4];
        double e=exp(-.5*(u*u/(sx*sx)+v*v/(sy*sy))), z=p[0]*e;
        value+=z; jac[0]=e;
        jac[1]=z*(u*c/(sx*sx)-v*s/(sy*sy));
        jac[2]=z*(u*s/(sx*sx)+v*c/(sy*sy));
        jac[3]=z*u*u/(sx*sx*sx); jac[4]=z*v*v/(sy*sy*sy);
        jac[5]=z*u*v*(1/(sy*sy)-1/(sx*sx));
    } else for(int k=0;k<8;k+=4) {
        double dx=x-p[k+1], dy=y-p[k+2], s=p[k+3], r=dx*dx+dy*dy;
        double e=exp(-r/(2*s*s)), z=p[k]*e;
        value+=z; jac[k]=e; jac[k+1]=z*dx/(s*s); jac[k+2]=z*dy/(s*s);
        jac[k+3]=z*r/(s*s*s);
    }
    jac[n-1]=1;
    return value;
}

BF_FN void blend_bounds(double* p, int n, const BlendStamp& s) {
    p[0]=fmin(4*s.peak,fmax(0.,p[0]));
    p[1]=fmin(s.width-.5,fmax(-.5,p[1])); p[2]=fmin(s.height-.5,fmax(-.5,p[2]));
    p[3]=fmin(4.,fmax(.7,p[3]));
    if(n==7) { p[4]=fmin(4.,fmax(.7,p[4])); p[5]=fmin(1.5707963267948966,fmax(-1.5707963267948966,p[5])); }
    else { p[4]=fmin(4*s.peak,fmax(0.,p[4]));
        p[5]=fmin(s.width-.5,fmax(-.5,p[5])); p[6]=fmin(s.height-.5,fmax(-.5,p[6])); p[7]=fmin(4.,fmax(.7,p[7])); }
    p[n-1]=fmin(3*s.noise,fmax(-3*s.noise,p[n-1]));
}

BF_FN bool blend_seed(BlendStamp& s, BlendFit& fit) {
    double sums[6]={}; int area=0, observed=0; s.peak=0; s.brightest=0;
    for(int q=0;q<s.width*s.height;++q) {
        if(s.use[q]) ++observed;
        if(!s.own[q]) continue;
        ++area; double z=fmax(s.value[q],0.), x=q%s.width, y=q/s.width;
        sums[0]+=z; sums[1]+=z*x; sums[2]+=z*y; sums[3]+=z*x*x; sums[4]+=z*x*y; sums[5]+=z*y*y;
        if(s.value[q]>s.peak) { s.peak=s.value[q]; s.brightest=q; }
    }
    if(s.noise<=0 || observed<32 || area<10 || sums[0]<=0) return false;
    double cx=sums[1]/sums[0], cy=sums[2]/sums[0];
    double vx=sums[3]/sums[0]-cx*cx, vy=sums[5]/sums[0]-cy*cy, cross=sums[4]/sums[0]-cx*cy;
    double spread=sqrt((vx-vy)*(vx-vy)+4*cross*cross);
    double major=.5*(vx+vy+spread), minor=.5*(vx+vy-spread);
    if(major/fmax(minor,.25)<1.5) return false;
    fit.parameters=7; fit.done=0; fit.valid=1; fit.damping=1e-3;
    fit.p[0]=s.peak; fit.p[1]=cx; fit.p[2]=cy; fit.p[3]=sqrt(fmax(major,.49)); fit.p[4]=sqrt(fmax(minor,.49));
    fit.p[5]=.5*atan2(2*cross,vx-vy); fit.p[6]=0;
    blend_bounds(fit.p,7,s);
    return true;
}

BF_FN void blend_step(BlendFit& f, const BlendStamp& s, double* normal, double* gradient, double cost) {
    // The normal equations are scratch after this solve. On CUDA, solve in
    // shared memory rather than spilling a private 9x9 matrix to local memory.
    int n=f.parameters; double* a=normal; double* rhs=gradient;
    for(int i=0;i<n;++i) {
        rhs[i]=-rhs[i];
        a[i*9+i]+=f.damping*fmax(normal[i*9+i],1e-12);
    }
    for(int k=0;k<n;++k) {
        int pivot=k;
        for(int i=k+1;i<n;++i) if(fabs(a[i*9+k])>fabs(a[pivot*9+k])) pivot=i;
        if(!isfinite(a[pivot*9+k]) || a[pivot*9+k]==0) { f.valid=0; f.done=1; return; }
        for(int j=k;j<n;++j) { double v=a[k*9+j];a[k*9+j]=a[pivot*9+j];a[pivot*9+j]=v; }
        double v=rhs[k];rhs[k]=rhs[pivot];rhs[pivot]=v;
        for(int i=k+1;i<n;++i) {
            double scale=a[i*9+k]/a[k*9+k];
            for(int j=k+1;j<n;++j) a[i*9+j]-=scale*a[k*9+j];
            rhs[i]-=scale*rhs[k];
        }
    }
    for(int i=n-1;i>=0;--i) { for(int j=i+1;j<n;++j) rhs[i]-=a[i*9+j]*rhs[j]; rhs[i]/=a[i*9+i]; }
    for(int i=0;i<n;++i) f.trial[i]=f.p[i]+rhs[i];
    blend_bounds(f.trial,n,s); f.cost=cost;
}

BF_FN void blend_finish(BlendFit& f,double trial) {
    if(!isfinite(trial)) { f.valid=0;f.done=1;return; }
    if(trial<=f.cost) {
        for(int i=0;i<f.parameters;++i) f.p[i]=f.trial[i];
        if(f.cost-trial<=1e-8*(1+f.cost)) f.done=1;
        f.cost=trial; f.damping=fmax(1e-12,f.damping*.1);
    } else f.damping=fmin(1e12,f.damping*10);
}

BF_FN bool blend_second(const BlendStamp& s,const BlendFit& single, int separation, BlendFit& pair) {
    double best=-1e300;int candidate=-1, px=s.brightest%s.width, py=s.brightest/s.width;
    for(int q=0;q<s.width*s.height;++q) if(s.use[q]) {
        int x=q%s.width,y=q/s.width;
        if((x-px)*(x-px)+(y-py)*(y-py)<separation*separation) continue;
        double j[9], r=s.value[q]-blend_model(single.p,7,x,y,j);
        if(r>best) { best=r;candidate=q; }
    }
    if(candidate<0 || best<3*s.noise) return false;
    pair.parameters=9;pair.done=0;pair.valid=1;pair.damping=1e-3;
    pair.p[0]=s.peak;pair.p[1]=px;pair.p[2]=py;pair.p[3]=fmin(single.p[3],single.p[4]);
    pair.p[4]=best;pair.p[5]=candidate%s.width;pair.p[6]=candidate/s.width;pair.p[7]=2;pair.p[8]=single.p[6];
    blend_bounds(pair.p,9,s);return true;
}

BF_FN bool blend_proposal(const BlendStamp& s,const BlendFit& single,const BlendFit& pair,int separation,int min_area,BlendProposal& out) {
    if(!single.done || !single.valid || !pair.done || !pair.valid) return false;
    int n=0;for(int q=0;q<s.width*s.height;++q)n+=s.use[q]!=0;
    if(single.cost-pair.cost-2*log((double)n)<10 || pair.cost/(n-9)>2) return false;
    for(int k=0;k<8;k+=4) if(pair.p[k]*sqrt(3.141592653589793)*pair.p[k+3]/s.noise<5) return false;
    double dx=pair.p[1]-pair.p[5],dy=pair.p[2]-pair.p[6];
    if(dx*dx+dy*dy<separation*separation) return false;
    int mx[2],my[2];
    for(int c=0;c<2;++c) { mx[c]=(int)floor(pair.p[c*4+1]+.5);my[c]=(int)floor(pair.p[c*4+2]+.5);
        if(mx[c]<0 || my[c]<0 || mx[c]>=s.width || my[c]>=s.height || !s.own[my[c]*s.width+mx[c]]) return false; }
    if((mx[0]-mx[1])*(mx[0]-mx[1])+(my[0]-my[1])*(my[0]-my[1])<separation*separation) return false;
    int first=my[0]*s.width+mx[0]<my[1]*s.width+mx[1]?0:1;
    for(int c=0;c<2;++c) { int k=(c^first)*4; for(int j=0;j<4;++j) out.component[c*4+j]=pair.p[k+j];
        out.marker[c]=my[c^first]*s.width+mx[c^first]; }
    int area[2]={},xmin[2]={16,16},xmax[2]={-1,-1},ymin[2]={16,16},ymax[2]={-1,-1};
    for(int q=0;q<s.width*s.height;++q) if(s.own[q]) {
        double z[2];int x=q%s.width,y=q/s.width;
        for(int c=0;c<2;++c) {const double* p=out.component+c*4;double dx=x-p[1],dy=y-p[2];z[c]=p[0]*exp(-(dx*dx+dy*dy)/(2*p[3]*p[3]));}
        int c=z[1]>z[0];++area[c];xmin[c]=x<xmin[c]?x:xmin[c];xmax[c]=x>xmax[c]?x:xmax[c];ymin[c]=y<ymin[c]?y:ymin[c];ymax[c]=y>ymax[c]?y:ymax[c];
    }
    for(int c=0;c<2;++c) {const double* p=out.component+c*4;
        if(area[c]<min_area || p[1]<xmin[c] || p[1]>xmax[c] || p[2]<ymin[c] || p[2]>ymax[c])return false;
        out.component[c*4+1]+=s.x0;out.component[c*4+2]+=s.y0; }
    return true;
}

#ifndef __CUDACC_RTC__
inline bool blend_fit_cpu(const BlendStamp& s,BlendFit& f) {
    for(int iteration=0;iteration<64;++iteration) {
        double normal[81]={},gradient[9]={},cost=0;
        for(int q=0;q<s.width*s.height;++q) if(s.use[q]) {
            double j[9],r=(blend_model(f.p,f.parameters,q%s.width,q/s.width,j)-s.value[q])/s.noise;
            cost+=r*r;for(int k=0;k<f.parameters;++k)j[k]/=s.noise;
            for(int a=0;a<f.parameters;++a){gradient[a]+=j[a]*r;for(int b=0;b<f.parameters;++b)normal[a*9+b]+=j[a]*j[b];}
        }
        blend_step(f,s,normal,gradient,cost);if(!f.valid)return false;
        double trial=0;for(int q=0;q<s.width*s.height;++q)if(s.use[q]){double j[9];double r=(blend_model(f.trial,f.parameters,q%s.width,q/s.width,j)-s.value[q])/s.noise;trial+=r*r;}
        blend_finish(f,trial);if(f.done)return f.valid;
    }
    return false;
}
#endif
#undef BF_FN
#endif
