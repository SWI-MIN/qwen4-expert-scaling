#include "ggml.h"
#include "router.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
int main(){
    float w[24]={};
    for(int i=0;i<24;i++) w[i]=float(24-i)/300;
    double t[32]={};
    for(int l:{8,10,12,16,20}) for(int u:{10,12,16,20,24}) if(u>l){
        for(int mode=1;mode<=5;mode++){
            for(int step=0;step<=10;step++){
                t[26]=double(step)/10;t[27]=3;t[28]=.25;
                t[l]=1;
                int k=q4route::select_k(w,l,u,mode,3,t,11);
                assert(k>=l && k<=u);
                if(mode==5)assert(k==l);
                if(mode==1 && step==0)assert(k==l);
                if(mode==2 && step==0)assert(k==u);
                if(mode==4 && step==10)assert(k==u);
                printf("%d %d %d %d %d\n",l,u,mode,step,k);
                t[l]=0;
            }
        }
    }
}
