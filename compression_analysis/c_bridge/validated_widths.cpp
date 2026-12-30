// Byte-compatible acceleration of the Python v3 codecs, not the legacy estimators.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

using Bytes = std::vector<uint8_t>;
static uint64_t mask(int bits) { return bits==64 ? ~uint64_t(0) : (uint64_t(1)<<bits)-1; }
static uint64_t load(const uint8_t* p,int n) {
    uint64_t v=0; for(int i=0;i<n;++i) v|=uint64_t(p[i])<<(8*i); return v;
}
static int64_t sign(uint64_t v,int bits) {
    v &= mask(bits);
    if(bits<64 && (v&(uint64_t(1)<<(bits-1)))) v|=~mask(bits);
    int64_t out; std::memcpy(&out,&v,8); return out;
}
static bool fits(int64_t v,int bits) {
    return v>=-(int64_t(1)<<(bits-1)) && v<=(int64_t(1)<<(bits-1))-1;
}
struct Bits {
    Bytes data; size_t position=0;
    void write(uint64_t v,int n) {
        if(data.size()<(position+n+7)/8) data.resize((position+n+7)/8,0);
        while(n) {
            int take=std::min(n,8-int(position%8));
            data[position/8]|=uint8_t(v&mask(take))<<(position%8);
            v>>=take; position+=take; n-=take;
        }
    }
    void append(const Bits& other) {
        size_t offset=0;
        while(offset<other.position) {
            int take=std::min<size_t>(8,other.position-offset);
            write(other.data[offset/8]&mask(take),take); offset+=take;
        }
    }
};
struct Reader {
    const Bytes& data; size_t position=0;
    uint64_t read(int n) {
        if(position+n>data.size()*8) throw std::runtime_error("truncated stream");
        uint64_t v=0; int shift=0;
        while(n) {
            int take=std::min(n,8-int(position%8));
            v|=uint64_t((data[position/8]>>(position%8))&mask(take))<<shift;
            position+=take; shift+=take; n-=take;
        }
        return v;
    }
};
struct Encoded {
    int mode=0,payload=0,prefix=0,selectors=0;
    std::array<int,8> patterns{};
    Bits body;
};
static const int bases[]={8,8,8,4,4,2};
static const int deltas[]={1,2,4,1,2,1};
static const int modes[]={3,4,5,7,8,9};

static Encoded bdi(const uint8_t* src,int n) {
    Encoded best; best.payload=n*8; best.prefix=4;
    best.body.data.assign(src,src+n); best.body.position=n*8;
    int bestsize=n+1;
    bool zero=true; for(int i=0;i<n;++i) zero &= src[i]==0;
    if(zero && 1<bestsize) {
        best.mode=1;best.payload=0;best.body=Bits();bestsize=1;
    }
    bool repeat=n && n%8==0;
    if(repeat) for(int i=8;i<n;++i) repeat &= src[i]==src[i%8];
    if(repeat && 9<bestsize) {
        best.mode=2;best.payload=64;best.body=Bits();
        best.body.data.assign(src,src+8);best.body.position=64;bestsize=9;
    }
    for(int c=0;c<6;++c) {
        int bw=bases[c],dw=deltas[c],count=n/bw,bits=bw*8;
        if(!n || n%bw) continue;
        int payload=bits+count*dw*8;
        int size=(4+payload+count+7)/8;
        if(size>=bestsize) continue; // Stable ties prefer the earlier candidate.
        uint64_t base=0;
        for(int i=0;i<count;++i) {
            uint64_t v=load(src+i*bw,bw);
            if(!fits(sign(v,bits),dw*8)) {base=v;break;}
        }
        std::vector<int> selectors(count);
        std::vector<int64_t> ds(count);
        bool valid=true;
        for(int i=0;i<count;++i) {
            uint64_t v=load(src+i*bw,bw);
            int64_t immediate=sign(v,bits),delta=sign((v-base)&mask(bits),bits);
            if(fits(immediate,dw*8)) { selectors[i]=1;ds[i]=immediate; }
            else if(fits(delta,dw*8)) { selectors[i]=0;ds[i]=delta; }
            else {valid=false;break;}
        }
        if(!valid) continue;
        Encoded candidate; candidate.mode=modes[c];candidate.payload=payload;
        candidate.prefix=4;candidate.selectors=count;
        candidate.body.write(base,bits);
        for(int s:selectors) candidate.body.write(s,1);
        for(int64_t d:ds) candidate.body.write(uint64_t(d)&mask(dw*8),dw*8);
        best=std::move(candidate);bestsize=size;
    }
    return best;
}

static Encoded fpc(const uint8_t* src,int n) {
    Encoded result; result.prefix=1;result.payload=n*8;
    result.body.data.assign(src,src+n);result.body.position=n*8;
    if(!n || n%4) return result;
    Bits prefixes,payload;std::array<int,8> counts{};
    for(int i=0;i<n/4;) {
        uint64_t w=load(src+i*4,4);
        if(w==0) {
            int run=1;
            while(i+run<n/4 && run<8 && load(src+(i+run)*4,4)==0) ++run;
            prefixes.write(0,3);prefixes.write(run-1,3);counts[0]+=run;i+=run;continue;
        }
        int pattern=7,width=32;uint64_t value=w;
        if(fits(sign(w,32),4)) {pattern=1;width=4;value=w&15;}
        else if(fits(sign(w,32),8)) {pattern=2;width=8;value=w&255;}
        else if(fits(sign(w,32),16)) {pattern=3;width=16;value=w&65535;}
        else if((w&65535)==0) {pattern=4;width=16;value=w>>16;}
        else if(fits(sign(w&65535,16),8) && fits(sign(w>>16,16),8)) {
            pattern=5;width=16;value=(w&255)|((w>>16)&255)<<8;
        } else if(w==(w&255)*0x01010101ULL) {pattern=6;width=8;value=w&255;}
        prefixes.write(pattern,3);payload.write(value,width);++counts[pattern];++i;
    }
    if((prefixes.position+payload.position+7)/8>=size_t(n)) return result;
    result.mode=1;result.prefix=1+int(prefixes.position);result.payload=int(payload.position);
    result.patterns=counts;result.body=Bits();result.body.append(prefixes);result.body.append(payload);
    return result;
}

static Bytes decode(int codec,int mode,const Bytes& body,int n) {
    if(mode==0) {
        if(body.size()!=size_t(n)) throw std::runtime_error("raw length");
        return body;
    }
    Bytes out;
    auto emit=[&](uint64_t value,int width) {for(int i=0;i<width;++i) out.push_back(uint8_t(value>>(8*i)));};
    if(codec==0) {
        if(mode==1) return Bytes(n,0);
        if(mode==2) {
            if(n%8 || body.size()<8) throw std::runtime_error("repeat length");
            for(int i=0;i<n/8;++i) out.insert(out.end(),body.begin(),body.begin()+8);
            return out;
        }
        int c=0;while(c<6 && modes[c]!=mode) ++c;
        if(c==6 || n%bases[c]) throw std::runtime_error("bad bdi mode");
        int bw=bases[c],dw=deltas[c],count=n/bw;
        Reader reader{body};uint64_t base=reader.read(bw*8);
        std::vector<int> selectors(count);for(int& s:selectors) s=int(reader.read(1));
        for(int s:selectors) {
            int64_t d=sign(reader.read(dw*8),dw*8);
            emit((s ? uint64_t(d) : base+uint64_t(d))&mask(bw*8),bw);
        }
    } else {
        if(mode!=1 || n%4) throw std::runtime_error("bad fpc mode");
        Reader reader{body};std::vector<std::pair<int,int>> tokens;int produced=0;
        while(produced<n/4) {
            int p=int(reader.read(3)),run=p ? 1 : int(reader.read(3))+1;
            tokens.push_back({p,run});produced+=run;
        }
        if(produced!=n/4) throw std::runtime_error("bad fpc run");
        for(auto t:tokens) {
            int p=t.first;
            if(p==0) {for(int i=0;i<t.second;++i) emit(0,4);continue;}
            int width=(p==1 ? 4 : (p==2||p==6 ? 8 : (p==7 ? 32 : 16)));
            uint64_t v=reader.read(width),word=v;
            if(p<=3) word=uint64_t(sign(v,width))&mask(32);
            else if(p==4) word=v<<16;
            else if(p==5) word=(uint64_t(sign(v&255,8))&65535)|((uint64_t(sign(v>>8,8))&65535)<<16);
            else if(p==6) word=v*0x01010101ULL;
            emit(word,4);
        }
    }
    if(out.size()!=size_t(n)) throw std::runtime_error("decoded length");
    return out;
}

static void metrics(const uint8_t* src,int n,int rep,double* out) {
    for(int i=0;i<6;++i) out[i]=std::numeric_limits<double>::quiet_NaN();
    int counts[256]={};for(int i=0;i<n;++i) ++counts[src[i]];
    double entropy=0;for(int c:counts) if(c) {double p=double(c)/n;entropy-=p*std::log2(p);}
    out[2]=entropy;
    if(n && n%4==0) {
        std::vector<uint32_t> words(n/4);for(int i=0;i<n/4;++i) words[i]=uint32_t(load(src+i*4,4));
        std::sort(words.begin(),words.end());int repeated=0;
        for(size_t a=0;a<words.size();) {
            size_t b=a+1;while(b<words.size() && words[a]==words[b]) ++b;
            if(b-a>1) repeated+=int(b-a);a=b;
        }
        out[3]=double(repeated)/words.size();
    }
    int width=rep==0 ? 4 : (rep==1 ? 1 : (rep==2 ? 2 : 4));
    if(!n || n%width) return;
    std::vector<double> values(n/width);int zeros=0;bool finite=true;
    for(int i=0;i<n/width;++i) {
        double value;
        if(rep==0) {uint32_t bits=uint32_t(load(src+i*4,4));float f;std::memcpy(&f,&bits,4);value=f;}
        else value=double(sign(load(src+i*width,width),width*8));
        values[i]=value;zeros+=value==0;finite &= std::isfinite(value);
    }
    out[0]=100.*zeros/values.size();
    if(values.size()>1 && (rep!=0 || finite)) {
        double total=0;int fit=0;
        for(size_t i=1;i<values.size();++i) {double d=values[i]-values[i-1];total+=std::abs(d);fit+=d>=-128 && d<=127;}
        out[4]=total/(values.size()-1);if(rep!=0) out[5]=double(fit)/(values.size()-1);
    }
    std::sort(values.begin(),values.end(),[](double a,double b) {return std::isnan(b) ? !std::isnan(a) : (!std::isnan(a) && a<b);});
    int unique=1;for(size_t i=1;i<values.size();++i)
        unique+=values[i]!=values[i-1] && !(std::isnan(values[i]) && std::isnan(values[i-1]));
    out[1]=unique;
}

extern "C" __declspec(dllexport) int ww_measure(const uint8_t* src,size_t count,int n,int rep,
    int32_t* meta,uint8_t* packed,uint8_t* framed,uint8_t* fallback,double* metric) {
    try {
        if(n<1 || n>512 || rep<0 || rep>3) return -1;
        for(size_t row=0;row<count;++row) {
            const uint8_t* raw=src+row*n;
            metrics(raw,n,rep,metric+row*6);
            for(int codec=0;codec<2;++codec) {
                Encoded e=codec==0 ? bdi(raw,n) : fpc(raw,n);
                int bits=codec==0 ? 4 : 1;
                Bits p;p.write(e.mode,bits);p.append(e.body);
                Bytes f={'B','1',uint8_t(e.mode),uint8_t(n&255),uint8_t(n>>8),0,0};
                if(codec==1) f[0]='F';
                f.insert(f.end(),e.body.data.begin(),e.body.data.end());
                Bytes fb;
                if(n<=int(p.data.size())) {fb.push_back(0);fb.insert(fb.end(),raw,raw+n);}
                else {fb.push_back(1);fb.insert(fb.end(),p.data.begin(),p.data.end());}
                // Independently parse all three emitted representations for every distinct source.
                auto verify=[&](const Bytes& decoded) {
                    if(decoded.size()!=size_t(n) || std::memcmp(decoded.data(),raw,n)) throw std::runtime_error("round trip");
                };
                verify(decode(codec,f[2],Bytes(f.begin()+7,f.end()),n));
                auto canonical_decode=[&](const Bytes& bytes) {
                    Reader r{bytes};int mode=int(r.read(bits));Bytes body;
                    int bodybits=int(bytes.size()*8)-bits;
                    Bits b;while(bodybits>0) {int take=std::min(bodybits,8);b.write(r.read(take),take);bodybits-=take;}
                    body=b.data;
                    if(mode==0) body.resize(n);
                    else if(codec==0 && mode==1) body.clear();
                    else if(codec==0 && mode==2) body.resize(8);
                    return decode(codec,mode,body,n);
                };
                verify(canonical_decode(p.data));
                verify(fb[0]==0 ? Bytes(fb.begin()+1,fb.end()) : canonical_decode(Bytes(fb.begin()+1,fb.end())));
                size_t pos=row*2+codec;int32_t* m=meta+pos*17;
                m[0]=e.mode;m[1]=int(p.data.size());m[2]=int(f.size());m[3]=int(fb.size());
                m[4]=e.payload;m[5]=e.prefix;m[6]=e.selectors;
                m[7]=(-(e.payload+e.prefix+e.selectors))&7;
                m[8]=int(f.size()*8)-(e.payload+e.prefix+e.selectors+m[7]);
                for(int k=0;k<8;++k) m[9+k]=e.patterns[k];
                std::memcpy(packed+pos*(n+1),p.data.data(),p.data.size());
                std::memcpy(framed+pos*(n+7),f.data(),f.size());
                std::memcpy(fallback+pos*(n+1),fb.data(),fb.size());
            }
        }
        return 0;
    } catch(...) {return -2;}
}
