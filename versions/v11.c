#include <string.h>
#include <math.h>
#include <stdlib.h>
typedef struct{const char*date,*home,*away;int hg,ag;}Match;
static double D(const char*s){return s&&strlen(s)>9?atoi(s)*365+atoi(s+5)*30.4+atoi(s+8):0;}
void predict(const Match*h,int n,const char*home,const char*away,double*p){
if(!h||n<1){p[0]=p[1]=p[2]=1./3;return;}
if(n>9999){h+=n-9999;n=9999;}
const char*nm[256];int T=0,id[9999],ix[2]={-1,-1};double td=-1e30;
double wt[9999],lg[2]={0},lw=0,r[2][256],nu[256],dn[256],x[2],f[2];
for(int i=n-1;i>=0;i--){const char*s[2]={h[i].home,h[i].away};int q[2]={-1,-1};
if(!s[0]||!s[1]||h[i].hg<0||h[i].ag<0){id[i]=-1;continue;}
for(int k=0;k<2;k++)for(int t=0;t<T;t++)if(!strcmp(nm[t],s[k]))q[k]=t;
if(T+(q[0]<0)+(q[1]<0&&strcmp(s[0],s[1])!=0)>256){id[i]=-1;continue;}
for(int k=0;k<2;k++)if(q[k]<0){q[k]=k&&!strcmp(s[0],s[1])?q[0]:(nm[T]=s[k],T++);}
id[i]=q[0]*256+q[1];wt[i]=D(h[i].date);if(wt[i]>td)td=wt[i];}
for(int i=0;i<n;i++)if(id[i]>=0){wt[i]=exp((wt[i]-td)*.00462);
lg[0]+=wt[i]*h[i].hg;lg[1]+=wt[i]*h[i].ag;lw+=wt[i];}
if(!(lw>0)){p[0]=p[1]=p[2]=1./3;return;}
for(int k=0;k<2;k++)lg[k]=lg[k]>0?lg[k]/lw:1;
for(int t=0;t<T;t++)r[1][t]=1;
for(int ps=0;ps<2;ps++){
for(int t=0;t<T;t++){nu[t]=1;dn[t]=1;}
for(int i=0;i<n;i++){if(id[i]<0)continue;int g[2]={h[i].hg,h[i].ag};
for(int k=0;k<2;k++){int t=k?id[i]%256:id[i]/256,o=k?id[i]/256:id[i]%256;
nu[t]+=wt[i]*g[ps?!k:k]/lg[ps?!k:k];dn[t]+=wt[i]*r[!ps][o];}}
for(int t=0;t<T;t++)r[ps][t]=nu[t]/dn[t];}
for(int t=0;t<T;t++){if(home&&!strcmp(nm[t],home))ix[0]=t;if(away&&!strcmp(nm[t],away))ix[1]=t;}
for(int k=0;k<2;k++){int t=ix[k],o=ix[1-k];x[k]=lg[k]*(t<0?1:r[0][t])*(o<0?1:r[1][o]);}
double m=x[0]>x[1]?x[0]:x[1],rho=m*.13>1?-1/m:-.13,sm;
if(m>100){double d=x[0]-x[1],v=sqrt(2*(x[0]+x[1]));
p[0]=.5*erfc((.5-d)/v);p[2]=.5*erfc((.5+d)/v);p[1]=fmax(0,1-p[0]-p[2]);}
else{int M=m>5?(int)(m+6*sqrt(m)+5):11;
f[0]=exp(-x[0]);f[1]=exp(-x[1]);p[0]=p[1]=p[2]=0;
for(int i=0;i<M;i++){for(int j=0;j<M;j++){double q=f[0]*f[1];
if(i<2&&j<2)q*=1+(i?-1:x[0])*(j?-1:x[1])*(i+j<2?-1:1)*rho*(i+j==2?-1:1);
p[i>j?0:i==j?1:2]+=q;f[1]*=x[1]/(j+1);}
f[1]=exp(-x[1]);f[0]*=x[0]/(i+1);}}
sm=p[0]+p[1]+p[2];for(int k=0;k<3;k++)p[k]=sm>0&&isfinite(sm)?p[k]/sm:1./3;}
