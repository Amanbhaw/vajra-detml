/* Deterministic pure-integer CNN for MNIST (Q16.16).
 * conv1 1->8 3x3 pad1, ReLU, maxpool2 -> conv2 8->16 3x3 pad1, ReLU, maxpool2 -> FC 784->10.
 * Full integer forward + backward (incl. Conv2D backward). SGD + momentum + stochastic rounding.
 * Built-in SHA-256 of weights. Bit-identical across ISAs.  usage: ./prog <epochs> [train_count] */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define FB 24
#define QONE (1<<FB)
#define H1 28
#define C1 8
#define H2 14          /* after pool1 */
#define C2 16
#define H3 7           /* after pool2 */
#define FLAT (C2*H3*H3) /* 16*7*7=784 */
#define OUT 10
#define NTR 60000
#define NTE 10000

/* ---- PRNG ---- */
static uint32_t rng=0x1337BEEFU;
static inline uint32_t dr(void){uint32_t x=rng;x^=x<<13;x^=x>>17;x^=x<<5;rng=x;return x;}
/* stochastic-rounding arithmetic shift (deterministic) */
static inline int64_t srsh(int64_t v,int b){int64_t q=v>>b;int64_t rem=v-(q<<b);if((int64_t)(dr()&((1LL<<b)-1))<rem)q++;return q;}

/* ---- SHA-256 ---- */
static const uint32_t K[64]={0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define RR(x,n) (((x)>>(n))|((x)<<(32-(n))))
typedef struct{uint32_t h[8];uint8_t b[64];uint64_t len;int fill;}SHA;
static void shblk(SHA*s,const uint8_t*b){uint32_t w[64];for(int i=0;i<16;i++)w[i]=((uint32_t)b[i*4]<<24)|((uint32_t)b[i*4+1]<<16)|((uint32_t)b[i*4+2]<<8)|b[i*4+3];for(int i=16;i<64;i++){uint32_t a0=RR(w[i-15],7)^RR(w[i-15],18)^(w[i-15]>>3),a1=RR(w[i-2],17)^RR(w[i-2],19)^(w[i-2]>>10);w[i]=w[i-16]+a0+w[i-7]+a1;}uint32_t a=s->h[0],b2=s->h[1],c=s->h[2],d=s->h[3],e=s->h[4],f=s->h[5],g=s->h[6],hh=s->h[7];for(int i=0;i<64;i++){uint32_t S1=RR(e,6)^RR(e,11)^RR(e,25),ch=(e&f)^((~e)&g),t1=hh+S1+ch+K[i]+w[i],S0=RR(a,2)^RR(a,13)^RR(a,22),mj=(a&b2)^(a&c)^(b2&c),t2=S0+mj;hh=g;g=f;f=e;e=d+t1;d=c;c=b2;b2=a;a=t1+t2;}s->h[0]+=a;s->h[1]+=b2;s->h[2]+=c;s->h[3]+=d;s->h[4]+=e;s->h[5]+=f;s->h[6]+=g;s->h[7]+=hh;}
static void shini(SHA*s){uint32_t iv[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};memcpy(s->h,iv,32);s->len=0;s->fill=0;}
static void shup(SHA*s,const uint8_t*d,size_t n){s->len+=n;while(n){size_t t=64-s->fill;if(t>n)t=n;memcpy(s->b+s->fill,d,t);s->fill+=t;d+=t;n-=t;if(s->fill==64){shblk(s,s->b);s->fill=0;}}}
static void shi32(SHA*s,int32_t v){uint32_t u=(uint32_t)v;uint8_t b[4]={(uint8_t)u,(uint8_t)(u>>8),(uint8_t)(u>>16),(uint8_t)(u>>24)};shup(s,b,4);}
static void shfin(SHA*s,uint8_t o[32]){uint64_t bl=s->len*8;uint8_t p=0x80;shup(s,&p,1);uint8_t z=0;while(s->fill!=56)shup(s,&z,1);uint8_t L[8];for(int i=0;i<8;i++)L[i]=(uint8_t)(bl>>(56-i*8));shup(s,L,8);for(int i=0;i<8;i++){o[i*4]=s->h[i]>>24;o[i*4+1]=s->h[i]>>16;o[i*4+2]=s->h[i]>>8;o[i*4+3]=s->h[i];}}

/* ---- weights ---- */
static int32_t W1[C1*1*9],b1[C1],W2[C2*C1*9],b2[C2],Wf[FLAT*OUT],bf[OUT];
static int64_t vW1[C1*1*9],vb1[C1],vW2[C2*C1*9],vb2[C2],vWf[FLAT*OUT],vbf[OUT];
static int64_t gW1[C1*1*9],gb1[C1],gW2[C2*C1*9],gb2[C2],gWf[FLAT*OUT],gbf[OUT];

/* ---- activations (one sample) ---- */
static int32_t c1[C1*H1*H1],a1[C1*H1*H1];
static int32_t p1[C1*H2*H2]; static uint8_t i1[C1*H2*H2];
static int32_t c2[C2*H2*H2],a2[C2*H2*H2];
static int32_t p2[C2*H3*H3]; static uint8_t i2[C2*H3*H3];
static int32_t lg[OUT];
/* grad buffers */
static int32_t dp2[C2*H3*H3],da2[C2*H2*H2],dp1[C1*H2*H2],da1[C1*H1*H1];

static int32_t *Xtr,*Xte; static uint8_t *Ytr,*Yte;
static int32_t* ldx(const char*p,int n){FILE*f=fopen(p,"rb");if(!f){perror(p);exit(1);}uint8_t*r=malloc((size_t)n*784*4);if(fread(r,1,(size_t)n*784*4,f)==0){};fclose(f);int32_t*o=malloc((size_t)n*784*4);for(size_t i=0;i<(size_t)n*784;i++){uint8_t*b=r+i*4;o[i]=((int32_t)((uint32_t)b[0]|((uint32_t)b[1]<<8)|((uint32_t)b[2]<<16)|((uint32_t)b[3]<<24)))<<8;}free(r);return o;}
static uint8_t* ldy(const char*p,int n){FILE*f=fopen(p,"rb");if(!f){perror(p);exit(1);}uint8_t*o=malloc(n);if(fread(o,1,n,f)==0){};fclose(f);return o;}

static void conv_fwd(const int32_t*in,const int32_t*wt,const int32_t*bs,int32_t*out,int Ci,int Co,int Hh){
    for(int oc=0;oc<Co;oc++)for(int y=0;y<Hh;y++)for(int x=0;x<Hh;x++){int64_t acc=(int64_t)bs[oc]<<FB;
        for(int ic=0;ic<Ci;ic++)for(int ky=-1;ky<=1;ky++){int iy=y+ky;if(iy<0||iy>=Hh)continue;for(int kx=-1;kx<=1;kx++){int ix=x+kx;if(ix<0||ix>=Hh)continue;
            acc+=(int64_t)in[(ic*Hh+iy)*Hh+ix]*(int64_t)wt[((oc*Ci+ic)*3+(ky+1))*3+(kx+1)];}}
        out[(oc*Hh+y)*Hh+x]=(int32_t)(acc>>FB);}
}
static void conv_bwd(const int32_t*dout,const int32_t*in,const int32_t*wt,int64_t*dW,int64_t*db,int32_t*din,int Ci,int Co,int Hh,int need){
    if(need)memset(din,0,sizeof(int32_t)*Ci*Hh*Hh);
    for(int oc=0;oc<Co;oc++)for(int y=0;y<Hh;y++)for(int x=0;x<Hh;x++){int32_t g=dout[(oc*Hh+y)*Hh+x];if(g==0)continue;db[oc]+=g;
        for(int ic=0;ic<Ci;ic++)for(int ky=-1;ky<=1;ky++){int iy=y+ky;if(iy<0||iy>=Hh)continue;for(int kx=-1;kx<=1;kx++){int ix=x+kx;if(ix<0||ix>=Hh)continue;
            int wi=((oc*Ci+ic)*3+(ky+1))*3+(kx+1);
            dW[wi]+=((int64_t)g*in[(ic*Hh+iy)*Hh+ix])>>FB;
            if(need)din[(ic*Hh+iy)*Hh+ix]+=(int32_t)(((int64_t)g*wt[wi])>>FB);}}
    }
}
static void pool_fwd(const int32_t*in,int32_t*out,uint8_t*idx,int C,int Hh){int Ho=Hh/2;
    for(int c=0;c<C;c++)for(int y=0;y<Ho;y++)for(int x=0;x<Ho;x++){int32_t bst=-2147483647-1;uint8_t bi=0;
        for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++){int32_t v=in[(c*Hh+(y*2+dy))*Hh+(x*2+dx)];if(v>bst){bst=v;bi=dy*2+dx;}}
        out[(c*Ho+y)*Ho+x]=bst;idx[(c*Ho+y)*Ho+x]=bi;}
}
static void pool_bwd(const int32_t*dout,const uint8_t*idx,int32_t*din,int C,int Hh){int Ho=Hh/2;memset(din,0,sizeof(int32_t)*C*Hh*Hh);
    for(int c=0;c<C;c++)for(int y=0;y<Ho;y++)for(int x=0;x<Ho;x++){uint8_t bi=idx[(c*Ho+y)*Ho+x];din[(c*Hh+(y*2+(bi>>1)))*Hh+(x*2+(bi&1))]=dout[(c*Ho+y)*Ho+x];}
}
/* integer exp for x<=0 */
static inline int32_t qexp(int32_t x){if(x>=0)return QONE;if(x<=-(16*QONE))return 0;int64_t y=((int64_t)x*24204406LL)>>FB;int32_t k=(int32_t)(y>>FB);uint64_t f=(uint64_t)(y-((int64_t)k<<FB));uint64_t p=161372ULL;p=931208ULL+((p*f)>>FB);p=4030331ULL+((p*f)>>FB);p=11629080ULL+((p*f)>>FB);p=16777216ULL+((p*f)>>FB);int sh=-k;if(sh>=31)return 0;return (int32_t)(p>>sh);}

static void forward(const int32_t*x){
    conv_fwd(x,W1,b1,c1,1,C1,H1); for(int i=0;i<C1*H1*H1;i++)a1[i]=c1[i]>0?c1[i]:0;
    pool_fwd(a1,p1,i1,C1,H1);
    conv_fwd(p1,W2,b2,c2,C1,C2,H2); for(int i=0;i<C2*H2*H2;i++)a2[i]=c2[i]>0?c2[i]:0;
    pool_fwd(a2,p2,i2,C2,H2);
    for(int o=0;o<OUT;o++){int64_t acc=(int64_t)bf[o]<<FB;for(int i=0;i<FLAT;i++)acc+=(int64_t)Wf[i*OUT+o]*(int64_t)p2[i];lg[o]=(int32_t)(acc>>FB);}
}
static int predict(const int32_t*x){forward(x);int b=0;for(int o=1;o<OUT;o++)if(lg[o]>lg[b])b=o;return b;}

int main(int argc,char**argv){
    int EP=argc>1?atoi(argv[1]):10; int NTRAIN=argc>2?atoi(argv[2]):NTR;
    Xtr=ldx("train_x.bin",NTR);Ytr=ldy("train_y.bin",NTR);Xte=ldx("test_x.bin",NTE);Yte=ldy("test_y.bin",NTE);
    /* He-ish init */
    for(int i=0;i<C1*9;i++)W1[i]=(int32_t)(dr()%(2*13696000+1))-13696000;
    for(int i=0;i<C2*C1*9;i++)W2[i]=(int32_t)(dr()%(2*4838400+1))-4838400;
    for(int i=0;i<FLAT*OUT;i++)Wf[i]=(int32_t)(dr()%(2*1468160+1))-1468160;
    int32_t lr=argc>3?atoi(argv[3]):164; int32_t mom=argc>4?atoi(argv[4]):32768;
    int *perm=malloc(NTR*sizeof(int));for(int i=0;i<NTR;i++)perm[i]=i;
    for(int ep=0;ep<EP;ep++){
        if(ep&&ep%4==0)lr-=lr>>1;
        for(int i=NTR-1;i>0;i--){int j=dr()%(i+1);int t=perm[i];perm[i]=perm[j];perm[j]=t;}
        for(int s=0;s<NTRAIN;s++){
            const int32_t*x=Xtr+(size_t)perm[s]*784;int y=Ytr[perm[s]];
            forward(x);
            int32_t m=lg[0];for(int o=1;o<OUT;o++)if(lg[o]>m)m=lg[o];
            int32_t e[OUT];int64_t se=0;for(int o=0;o<OUT;o++){e[o]=qexp(lg[o]-m);se+=e[o];}
            int32_t dlg[OUT];for(int o=0;o<OUT;o++){int32_t pr=se?(int32_t)(((int64_t)e[o]<<FB)/se):0;dlg[o]=pr-((o==y)?QONE:0);}
            /* FC backward */
            memset(gWf,0,sizeof(gWf));memset(gbf,0,sizeof(gbf));
            int32_t dflat[FLAT];
            for(int i=0;i<FLAT;i++){int64_t a=0;for(int o=0;o<OUT;o++)a+=(int64_t)Wf[i*OUT+o]*(int64_t)dlg[o];dflat[i]=(int32_t)(a>>FB);}
            for(int o=0;o<OUT;o++){gbf[o]=dlg[o];for(int i=0;i<FLAT;i++)gWf[i*OUT+o]=((int64_t)dlg[o]*p2[i])>>FB;}
            /* unflatten -> dp2, pool2 bwd -> da2, relu2 */
            for(int i=0;i<FLAT;i++)dp2[i]=dflat[i];
            pool_bwd(dp2,i2,da2,C2,H2); for(int i=0;i<C2*H2*H2;i++)if(c2[i]<=0)da2[i]=0;
            /* conv2 bwd -> dp1 (need din), gW2 gb2 */
            memset(gW2,0,sizeof(gW2));memset(gb2,0,sizeof(gb2));
            conv_bwd(da2,p1,W2,gW2,gb2,dp1,C1,C2,H2,1);
            /* pool1 bwd -> da1, relu1 */
            pool_bwd(dp1,i1,da1,C1,H1); for(int i=0;i<C1*H1*H1;i++)if(c1[i]<=0)da1[i]=0;
            /* conv1 bwd (no din), gW1 gb1 */
            memset(gW1,0,sizeof(gW1));memset(gb1,0,sizeof(gb1));
            conv_bwd(da1,x,W1,gW1,gb1,NULL,1,C1,H1,0);
            /* SGD + momentum + stochastic rounding */
            #define UPD(Wn,vn,gn,N) for(int _i=0;_i<N;_i++){int64_t u=srsh((int64_t)lr*gn[_i],FB);vn[_i]=((mom*vn[_i])>>FB)-u;Wn[_i]+=(int32_t)vn[_i];}
            UPD(Wf,vWf,gWf,FLAT*OUT); UPD(bf,vbf,gbf,OUT);
            UPD(W2,vW2,gW2,C2*C1*9);  UPD(b2,vb2,gb2,C2);
            UPD(W1,vW1,gW1,C1*9);     UPD(b1,vb1,gb1,C1);
        }
        int corr=0;for(int s=0;s<NTE;s++)if(predict(Xte+(size_t)s*784)==Yte[s])corr++;
        printf("  cnn ep%2d test acc %.2f%%\n",ep+1,corr*100.0/NTE);fflush(stdout);
    }
    SHA sh;shini(&sh);
    for(int i=0;i<C1*9;i++)shi32(&sh,W1[i]);for(int i=0;i<C1;i++)shi32(&sh,b1[i]);
    for(int i=0;i<C2*C1*9;i++)shi32(&sh,W2[i]);for(int i=0;i<C2;i++)shi32(&sh,b2[i]);
    for(int i=0;i<FLAT*OUT;i++)shi32(&sh,Wf[i]);for(int i=0;i<OUT;i++)shi32(&sh,bf[i]);
    uint8_t dg[32];shfin(&sh,dg);printf("Canonical SHA-256 (weights): ");for(int i=0;i<32;i++)printf("%02x",dg[i]);printf("\n");
    return 0;
}
