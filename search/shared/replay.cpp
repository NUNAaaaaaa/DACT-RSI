#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
// input arrays supplied by replay.py, doubles except int32 index tables.
extern "C" void calc(int G,int S,const double *a,const int *ids,const double *x,const double *b,const double *v,
 const double *base,const double *len,const double *mem,const int *off,const double *hist,const int *roles,
 const int *cycle,double *out){
 #pragma omp parallel for schedule(dynamic,8)
 for(int s=0;s<S;s++){
   const auto m=mem+s*8;
   for(int g=0;g<G;g++){
     int rule[24]; double delta=0;
     for(int i=0;i<12;i++){
       int start=(12*g+i)*4;
       double first=0,second=0;int k=-1,l=-1;
       for(int j=start;j<start+4;j++){
         double p=a[j]*m[ids[j]];
         if(p>first){second=first;l=k;first=p;k=j;}
         else if(p>second){second=p;l=j;}
       }
       int choice=-1;double high=1e-9;
       for(int j:{k,l}){
         if(j<0)continue;
         double num=0,den=0;
         int d=s*8+ids[j];
         for(int r=off[d];r<off[d+1];r++){
           double dist=0;
           for(int h=0;h<8;h++)dist=max(dist,abs(x[j*8+h]-hist[9*r+h]));
           double w=max(0.,1.-dist);
           num+=w*hist[9*r+8];den+=w;
         }
         double score=(b[j]+num)/(1+den);
         if(score>high){choice=j;high=score;}
       }
       for(int h=0;h<2;h++){
         bool take=choice>=0 && v[2*choice+h]>1e-9;
         rule[2*i+h]=take?choice%4:4;
         if(take)delta+=v[2*choice+1-h];
       }
     }
     auto y=out+(s*G+g)*9;
     y[0]=delta/24;
     for(int t=0;t<6;t++){
       double best[4]={1e10,1e10,1e10,1e10};
       for(int u=0;u<4;u++){
          int r=cycle[4*t+u],src=roles[4*r],target=roles[4*r+3];
          auto z=len+(((g*4+src)*4+target)*5+rule[r])*4;
          for(int i=0;i<4;i++)best[i]=min(best[i],z[i]);
       }
       for(int i=0;i<4;i++)y[i+1]+=best[i]/6;
     }
     // Mirror the original one-measurement protocol to validate per-map means.
     for(int r=0;r<24;r++){
       auto z=len+(((g*4+roles[4*r])*4+roles[4*r+3])*5+rule[r])*4;
       for(int i=0;i<4;i++)y[5+i]+=z[i]/24;
     }
   }
 }
}
