// Used inside q4route in the separate supplemental library only.
static double gap_median(const double * values,int n) {
    double v[16];
    std::copy_n(values,n,v);
    std::sort(v,v+n);
    return (v[(n-1)/2]+v[n/2])/2;
}
static int gap_k(const float * w,int l,int u,int mode) {
    GGML_ASSERT(l==8 && u==16 && mode>=6 && mode<=8);
    const int n=u-l;
    double g[16], deviations[16];
    for(int i=0;i<n;i++) {
        const double left=w[l+i-1], right=w[l+i];
        g[i]=std::max(0.0,(left-right)/std::max(left,1e-30));
    }
    if(mode==6) {
        const double * best=std::max_element(g,g+n);
        return *best>0 ? l+int(best-g) : u;
    }
    double cutoff=0.20;
    if(mode==8) {
        const double med=gap_median(g,n);
        for(int i=0;i<n;i++) deviations[i]=std::abs(g[i]-med);
        cutoff=std::max(0.10,med+3.0*1.4826*gap_median(deviations,n));
    }
    for(int i=0;i<n;i++) {
        if(mode==7 ? g[i]>=cutoff : g[i]>cutoff) return l+i;
    }
    return u;
}

