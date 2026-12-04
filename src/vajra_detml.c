/* Pure-integer Q16.16 MNIST trainer 784->128->10. Zero float, zero libm.
 * Deterministic & bit-identical across ISAs. Built-in SHA-256 of final weights.
 * usage: ./prog <epochs>                                                      */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FRAC_BITS 16
#define Q_ONE (1<<FRAC_BITS)
#define IN_DIM 784
#define HID 128
#define OUT 10
#define NTR 60000
#define NTE 10000
#define BS 64

/* ---- integer exp for x<=0 (Q16.16), base-2 split + degree-3 poly ---- */
static inline int32_t q16_exp_neg(int32_t x){
    if(x>=0) return Q_ONE;
    if(x<=-(12*Q_ONE)) return 0;
    int64_t y=((int64_t)x*94548LL)>>FRAC_BITS;       /* x*log2(e) */
    int32_t k=(int32_t)(y>>FRAC_BITS);               /* floor, k<=0 */
    uint32_t f=(uint32_t)(y-((int64_t)k<<FRAC_BITS));
    uint64_t p=3638ULL;
    p=15743ULL+((p*f)>>FRAC_BITS);
    p=45426ULL+((p*f)>>FRAC_BITS);
    p=65536ULL+((p*f)>>FRAC_BITS);
    int32_t sh=-k; if(sh>=31) return 0;
    return (int32_t)(p>>sh);
}

/* ---- deterministic PRNG ---- */
static uint32_t rng_state=0x1337BEEFU;
static inline uint32_t det_rand(void){uint32_t x=rng_state;x^=x<<13;x^=x>>17;x^=x<<5;rng_state=x;return x;}

/* ---- SHA-256 (NIST-verified) ---- */
static const uint32_t K256[64]={
0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROR(x,n) (((x)>>(n))|((x)<<(32-(n))))
typedef struct{uint32_t h[8];uint8_t buf[64];uint64_t len;int fill;}SHA;
static void sha_blk(SHA*s,const uint8_t*b){
    uint32_t w[64];
    for(int i=0;i<16;i++)w[i]=((uint32_t)b[i*4]<<24)|((uint32_t)b[i*4+1]<<16)|((uint32_t)b[i*4+2]<<8)|b[i*4+3];
    for(int i=16;i<64;i++){uint32_t s0=ROR(w[i-15],7)^ROR(w[i-15],18)^(w[i-15]>>3);uint32_t s1=ROR(w[i-2],17)^ROR(w[i-2],19)^(w[i-2]>>10);w[i]=w[i-16]+s0+w[i-7]+s1;}
    uint32_t a=s->h[0],bb=s->h[1],c=s->h[2],d=s->h[3],e=s->h[4],f=s->h[5],g=s->h[6],hh=s->h[7];
    for(int i=0;i<64;i++){uint32_t S1=ROR(e,6)^ROR(e,11)^ROR(e,25);uint32_t ch=(e&f)^((~e)&g);uint32_t t1=hh+S1+ch+K256[i]+w[i];uint32_t S0=ROR(a,2)^ROR(a,13)^ROR(a,22);uint32_t maj=(a&bb)^(a&c)^(bb&c);uint32_t t2=S0+maj;hh=g;g=f;f=e;e=d+t1;d=c;c=bb;bb=a;a=t1+t2;}
    s->h[0]+=a;s->h[1]+=bb;s->h[2]+=c;s->h[3]+=d;s->h[4]+=e;s->h[5]+=f;s->h[6]+=g;s->h[7]+=hh;
}
static void sha_init(SHA*s){uint32_t iv[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};memcpy(s->h,iv,32);s->len=0;s->fill=0;}
static void sha_upd(SHA*s,const uint8_t*d,size_t n){s->len+=n;while(n){size_t t=64-s->fill;if(t>n)t=n;memcpy(s->buf+s->fill,d,t);s->fill+=t;d+=t;n-=t;if(s->fill==64){sha_blk(s,s->buf);s->fill=0;}}}
/* feed an int32 as canonical little-endian (endian-safe on big-endian too) */
static void sha_upd_i32(SHA*s,int32_t v){uint32_t u=(uint32_t)v;uint8_t b[4]={(uint8_t)(u),(uint8_t)(u>>8),(uint8_t)(u>>16),(uint8_t)(u>>24)};sha_upd(s,b,4);}
static void sha_final(SHA*s,uint8_t out[32]){uint64_t bl=s->len*8;uint8_t pad=0x80;sha_upd(s,&pad,1);uint8_t z=0;while(s->fill!=56)sha_upd(s,&z,1);uint8_t L[8];for(int i=0;i<8;i++)L[i]=(uint8_t)(bl>>(56-i*8));sha_upd(s,L,8);for(int i=0;i<8;i++){out[i*4]=s->h[i]>>24;out[i*4+1]=s->h[i]>>16;out[i*4+2]=s->h[i]>>8;out[i*4+3]=s->h[i];}}

/* ---- weights ---- */
static int32_t W1[IN_DIM][HID],b1[HID],W2[HID][OUT],b2[OUT];
static int64_t vW1[IN_DIM][HID],vb1[HID],vW2[HID][OUT],vb2[OUT];
static int64_t gW1[IN_DIM][HID],gb1[HID],gW2[HID][OUT],gb2[OUT];

/* ---- data (read little-endian explicitly -> endian safe) ---- */
static int32_t *Xtr,*Xte; static uint8_t *Ytr,*Yte;
static int32_t* load_x(const char*p,int n){
    FILE*f=fopen(p,"rb"); if(!f){perror(p);exit(1);}
    uint8_t*raw=malloc((size_t)n*IN_DIM*4); fread(raw,1,(size_t)n*IN_DIM*4,f); fclose(f);
    int32_t*out=malloc((size_t)n*IN_DIM*sizeof(int32_t));
    for(size_t i=0;i<(size_t)n*IN_DIM;i++){uint8_t*b=raw+i*4;out[i]=(int32_t)((uint32_t)b[0]|((uint32_t)b[1]<<8)|((uint32_t)b[2]<<16)|((uint32_t)b[3]<<24));}
    free(raw); return out;
}
static uint8_t* load_y(const char*p,int n){FILE*f=fopen(p,"rb");if(!f){perror(p);exit(1);}uint8_t*o=malloc(n);fread(o,1,n,f);fclose(f);return o;}

static inline int32_t qmul(int32_t a,int32_t b){return (int32_t)(((int64_t)a*(int64_t)b)>>FRAC_BITS);}

static void forward(const int32_t*x,int32_t*hid,int32_t*logit){
    for(int h=0;h<HID;h++){int64_t acc=(int64_t)b1[h]<<FRAC_BITS;for(int i=0;i<IN_DIM;i++)acc+=(int64_t)W1[i][h]*(int64_t)x[i];int32_t v=(int32_t)(acc>>FRAC_BITS);hid[h]=v>0?v:0;}
    for(int o=0;o<OUT;o++){int64_t acc=(int64_t)b2[o]<<FRAC_BITS;for(int h=0;h<HID;h++)acc+=(int64_t)W2[h][o]*(int64_t)hid[h];logit[o]=(int32_t)(acc>>FRAC_BITS);}
}
static int predict(const int32_t*x){int32_t hid[HID],lg[OUT];forward(x,hid,lg);int best=0;for(int o=1;o<OUT;o++)if(lg[o]>lg[best])best=o;return best;}

static inline int32_t sr_div(int64_t g,int bn){int64_t q=g/bn,r=g%bn;if(r<0){if((int64_t)(det_rand()%bn)<-r)q-=1;}else{if((int64_t)(det_rand()%bn)<r)q+=1;}return (int32_t)q;}
int main(int argc,char**argv){
    int EPOCHS = argc>1?atoi(argv[1]):12;
    Xtr=load_x("train_x.bin",NTR); Ytr=load_y("train_y.bin",NTR);
    Xte=load_x("test_x.bin",NTE);  Yte=load_y("test_y.bin",NTE);

    /* He-ish init, uniform [-r,r], Q16.16 */
    int32_t r1=5735, r2=14189;
    for(int i=0;i<IN_DIM;i++)for(int h=0;h<HID;h++)W1[i][h]=(int32_t)(det_rand()%(2*r1+1))-r1;
    for(int h=0;h<HID;h++)for(int o=0;o<OUT;o++)W2[h][o]=(int32_t)(det_rand()%(2*r2+1))-r2;

    int32_t lr_q=6554;      /* 0.1 in Q16.16 */
    int32_t mom_q=58982;    /* 0.9 */
    int *perm=malloc(NTR*sizeof(int)); for(int i=0;i<NTR;i++)perm[i]=i;

    for(int ep=0;ep<EPOCHS;ep++){
        if(ep && (ep%4==0)) lr_q -= lr_q>>1;  /* step LR decay */
        /* deterministic Fisher-Yates shuffle */
        for(int i=NTR-1;i>0;i--){int j=det_rand()%(i+1);int t=perm[i];perm[i]=perm[j];perm[j]=t;}
        for(int bstart=0;bstart<NTR;bstart+=BS){
            memset(gW1,0,sizeof(gW1));memset(gb1,0,sizeof(gb1));memset(gW2,0,sizeof(gW2));memset(gb2,0,sizeof(gb2));
            int bend=bstart+BS; if(bend>NTR)bend=NTR; int bn=bend-bstart;
            for(int s=bstart;s<bend;s++){
                const int32_t*x=Xtr+(size_t)perm[s]*IN_DIM; int y=Ytr[perm[s]];
                int32_t hid[HID],lg[OUT]; forward(x,hid,lg);
                int32_t m=lg[0];for(int o=1;o<OUT;o++)if(lg[o]>m)m=lg[o];
                int32_t e[OUT];int64_t se=0;for(int o=0;o<OUT;o++){e[o]=q16_exp_neg(lg[o]-m);se+=e[o];}
                int32_t dz2[OUT];
                for(int o=0;o<OUT;o++){int32_t p=se?(int32_t)(((int64_t)e[o]<<FRAC_BITS)/se):0;dz2[o]=p-((o==y)?Q_ONE:0);}
                int32_t dz1[HID];
                for(int h=0;h<HID;h++){if(hid[h]<=0){dz1[h]=0;continue;}int64_t a=0;for(int o=0;o<OUT;o++)a+=(int64_t)W2[h][o]*(int64_t)dz2[o];dz1[h]=(int32_t)(a>>FRAC_BITS);}
                for(int o=0;o<OUT;o++){gb2[o]+=dz2[o];for(int h=0;h<HID;h++)gW2[h][o]+=qmul(dz2[o],hid[h]);}
                for(int h=0;h<HID;h++){if(dz1[h]==0)continue;gb1[h]+=dz1[h];for(int i=0;i<IN_DIM;i++)gW1[i][h]+=qmul(dz1[h],x[i]);}
            }
            /* average grad over batch, momentum update */
            for(int o=0;o<OUT;o++){int32_t g=sr_div(gb2[o],bn);vb2[o]=((mom_q*vb2[o])>>FRAC_BITS)-(((int64_t)lr_q*g)>>FRAC_BITS);b2[o]+=(int32_t)vb2[o];
                for(int h=0;h<HID;h++){int32_t gg=sr_div(gW2[h][o],bn);vW2[h][o]=((mom_q*vW2[h][o])>>FRAC_BITS)-(((int64_t)lr_q*gg)>>FRAC_BITS);W2[h][o]+=(int32_t)vW2[h][o];}}
            for(int h=0;h<HID;h++){int32_t g=sr_div(gb1[h],bn);vb1[h]=((mom_q*vb1[h])>>FRAC_BITS)-(((int64_t)lr_q*g)>>FRAC_BITS);b1[h]+=(int32_t)vb1[h];
                for(int i=0;i<IN_DIM;i++){int32_t gg=sr_div(gW1[i][h],bn);vW1[i][h]=((mom_q*vW1[i][h])>>FRAC_BITS)-(((int64_t)lr_q*gg)>>FRAC_BITS);W1[i][h]+=(int32_t)vW1[i][h];}}
        }
        int corr=0;for(int s=0;s<NTE;s++)if(predict(Xte+(size_t)s*IN_DIM)==Yte[s])corr++;
        printf("  int ep%2d test acc %.2f%%\n",ep+1,corr*100.0/NTE);
        fflush(stdout);
    }
    /* hash all weights (canonical little-endian) */
    SHA sh; sha_init(&sh);
    for(int i=0;i<IN_DIM;i++)for(int h=0;h<HID;h++)sha_upd_i32(&sh,W1[i][h]);
    for(int h=0;h<HID;h++)sha_upd_i32(&sh,b1[h]);
    for(int h=0;h<HID;h++)for(int o=0;o<OUT;o++)sha_upd_i32(&sh,W2[h][o]);
    for(int o=0;o<OUT;o++)sha_upd_i32(&sh,b2[o]);
    /* export trained weights as canonical little-endian int32 (for Python inference) */
    { FILE*wf=fopen("vajra_weights.bin","wb");
      if(wf){ uint8_t bb[4];
        #define WR(v) do{uint32_t _u=(uint32_t)(v);bb[0]=(uint8_t)_u;bb[1]=(uint8_t)(_u>>8);bb[2]=(uint8_t)(_u>>16);bb[3]=(uint8_t)(_u>>24);fwrite(bb,1,4,wf);}while(0)
        for(int i=0;i<IN_DIM;i++)for(int h=0;h<HID;h++)WR(W1[i][h]);
        for(int h=0;h<HID;h++)WR(b1[h]);
        for(int h=0;h<HID;h++)for(int o=0;o<OUT;o++)WR(W2[h][o]);
        for(int o=0;o<OUT;o++)WR(b2[o]);
        #undef WR
        fclose(wf); }
    }
    uint8_t dg[32]; sha_final(&sh,dg);
    printf("Canonical SHA-256 (weights): ");for(int i=0;i<32;i++)printf("%02x",dg[i]);printf("\n");
    return 0;
}
