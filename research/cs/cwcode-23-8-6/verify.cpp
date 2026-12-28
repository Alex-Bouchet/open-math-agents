// A(23,8,6). Standalone finite enumeration by Alex-Bouchet, assisted by Codex.
// Build with g++ -O3 -std=c++17 verify.cpp -o verify
// Requires C++17 with GCC/Clang popcount and ctz. Generates all cases from scratch.
// Credit: LTS cwcode-23-8-6, board notes 3269287 and 3292941 (point degrees,
// determinant obstruction, joint saturated links and restricted completions).
// Prior lower bound: the classical Witt design. See REPORT.md for the argument.
// Define REVERSE_ORDER at compile time for a second pass with reversed roots.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <iterator>
#include <utility>
#include <set>
#include <vector>
using namespace std;
using Row=array<int,5>;                // 5 symbols, -1 for a blank
using Grid=vector<Row>;
using Arm=array<int,16>;               // the 16 noncommon rows, as 21-bit subsets
using Perm=array<int,4>;
vector<Perm> perms;
vector<Arm> roots;
inline int pc(int m){return __builtin_popcount(unsigned(m));}
inline int low(int m){return __builtin_ctz(unsigned(m));}
void check(bool v,const char* s){if(!v){cerr<<"CHECK FAILED: "<<s<<endl;exit(2);}}
int agree(const Row &a,const Row &b){
    int n=0;
    for(int i=0;i<5;i++)n+=a[i]>=0 && a[i]==b[i];
    return n;
}
int entry(int row,int column){
    int a=(row>>(4*column))&15;
    return a ? low(a) : 4;
}
// To discard a duplicate we require an explicit permutation onto a retained arm.
// Every intermediate filter is optional. False negatives just retain more arms.
struct Iso {
    const Arm &a,&b;
    int targets[5][5]={}, to[5], pi[5];
    Iso(const Arm &a,const Arm &b):a(a),b(b){}
    bool match(int k,int used,const array<int,16> &possible){
        if(k==5){
            Arm image{};
            for(int r=0;r<16;r++){
                image[r]=a[r]&(1<<20);
                for(int c=0;c<5;c++){
                    int v=entry(a[r],c);
                    if(v!=4)image[r]|=1<<(4*to[c]+perms[pi[c]][v]);
                }
            }
            sort(image.begin(),image.end());
            return image==b;
        }
        for(int d=0;d<5;d++)if(!(used>>d&1)){
            for(int p=0;p<24;p++){
                array<int,16> next{};
                int r=0;
                for(;r<16;r++){
                    int v=entry(a[r],k);
                    next[r]=possible[r]&targets[d][v==4?4:perms[p][v]];
                    if(!next[r])break;
                }
                if(r==16){
                    to[k]=d;pi[k]=p;
                    if(match(k+1,used|(1<<d),next))return true;
                }
            }
        }
        return false;
    }
    bool run(){
        array<int,16> possible{};
        for(int r=0;r<16;r++){
            for(int c=0;c<5;c++)targets[c][entry(b[r],c)]|=1<<r;
            for(int t=0;t<16;t++)if((a[r]>>20)==(b[t]>>20))possible[r]|=1<<t;
        }
        return match(0,0,possible);
    }
};
long long links=0,pointed=0;
void register_link(const Grid &g){
    check(g.size()==17,"outside point count");
    // Make the lines of the 22-point link. The chosen full line occupies 0..4.
    vector<int> L(21);
    L[0]=31;
    for(int c=0;c<5;c++)for(int v=0;v<4;v++){
        int &line=L[1+4*c+v]; line=1<<c;
        for(int r=0;r<17;r++)if(g[r][c]==v)line|=1<<(5+r);
    }
    for(int i=0;i<21;i++){
        check(pc(L[i])==5,"bad line size");
        for(int j=0;j<i;j++)check(pc(L[i]&L[j])<=1,"bad link");
    }
    ++links;
    for(int y=0;y<22;y++){
        vector<int> labels;
        for(int line:L)if(line>>y&1)
            for(int x=0;x<22;x++)if(x!=y && (line>>x&1))labels.push_back(x);
        if(labels.size()!=20)continue;
        int idx[22];fill(idx,idx+22,20);
        for(int i=0;i<20;i++)idx[labels[i]]=i;
        Arm a{};int n=0;
        for(int line:L)if(!(line>>y&1)){
            int mask=0;
            for(int x=0;x<22;x++)if(line>>x&1)mask|=1<<idx[x];
            a[n++]=mask;
        }
        check(n==16,"wrong arm");
        ++pointed;
        sort(a.begin(),a.end());
        bool seen=false;
        for(const Arm &b:roots)if(Iso(a,b).run()){seen=true;break;}
        if(!seen)roots.push_back(a);
    }
}
// Fill each column independently with the symbols still needed, plus one blank.
// Instead of iterating column permutations, build one partial row at a time.
// The first column still lacking a blank must get its blank on this row:
// this only orders the partial rows, as their nonempty blank sets are disjoint.
struct Fill {
    Grid g;
    int left[5][5]={};
    void row(int k){
        if(k==0){register_link(g);return;}
        int c=0;while(c<5 && !left[c][4])c++;
        if(c==5)return;
        Row a{};
        extend(k,0,c,a);
    }
    void extend(int k,int c,int forced,Row &a){
        if(c==5){
            int blanks=0;for(int j=0;j<5;j++)blanks+=left[j][4];
            if(blanks<k-1)return;
            for(const Row &r:g)if(agree(r,a)>1)return;
            g.push_back(a);row(k-1);g.pop_back();
            return;
        }
        for(int v=(c==forced?4:0);v<5;v++)if(left[c][v]){
            left[c][v]--;a[c]=(v==4?-1:v);
            extend(k,c+1,forced,a);
            left[c][v]++;
        }
    }
    void run(const Grid &initial){
        g=initial;
        for(int c=0;c<5;c++){
            for(int v=0;v<4;v++)left[c][v]=4;
            left[c][4]=1;
            for(const Row &r:g)if(--left[c][r[c]]<0)return;
        }
        row(17-int(g.size()));
    }
};
long long no_four=0,full[17]={};
void enumerate(Grid &g,const Grid &choices,bool special){
    if(special && g.size()==12){++no_four;return;}
    if(!special && g.size()>=12){
        ++full[g.size()];
        Fill().run(g);
        if(g.size()==16)return;
    }
    for(int i=0;i<int(choices.size());i++){
        if(g.size()+choices.size()-i<12)break;
        const Row &a=choices[i];
        // Check the 1-missing-partner condition only on completed prefix rows.
        int misses=0;
        bool ok=true;
        for(const Row &r:g)if(!agree(r,a)){
            if(++misses>1){ok=false;break;}
            for(const Row &s:g)if(!agree(r,s)){ok=false;break;}
        }
        if(!ok)continue;
        Grid next;
        for(int j=i+1;j<int(choices.size());j++)
            if(agree(a,choices[j])<2)next.push_back(choices[j]);
        g.push_back(a);enumerate(g,next,special);g.pop_back();
    }
}
void classify(){
    Perm p={0,1,2,3};do{perms.push_back(p);}while(next_permutation(p.begin(),p.end()));
    Grid g,choices;
    Row v={0,1,2,3,4};
    do{bool valid=true;for(int i=0;i<5;i++)if(v[i]==i)valid=false;
        if(valid)choices.push_back(v);
    }while(next_permutation(v.begin(),v.end()));
    check(choices.size()==44,"derangements");enumerate(g,choices,true);
    check(no_four==0,"handle an extra family of links");
    for(int i=0;i<4;i++)g.push_back({0,i,i,i,i});
    g.push_back({1,0,1,2,3});
    choices.clear();
    for(int t=1;t<=3;t++)for(auto p:perms){
        Row a={t,p[0],p[1],p[2],p[3]};
        if(agree(a,g.back())<=1)choices.push_back(a);
    }
    enumerate(g,choices,false);
    cout<<"No-four cases "<<no_four<<"; normalized full sets";
    for(int s=12;s<=16;s++)cout<<" "<<full[s];
    cout<<"\nLinks "<<links<<", pointed "<<pointed<<", templates "<<roots.size()<<endl;
    check(roots.size()>0,"empty classification");
}


// For each pair of rooted links, run over all ways of identifying the five
// common groups, then search the 24 symbol permutations within each group.
// A forbidden triple is recorded as a bit mask on the LAST group assigned.
struct Join {
    int send[4][4]={};             // permutations sending one symbol to another
    int bad[5][5][5][24][24];     // i,j,k, permutation i, permutation j -> forbidden k
    int badZ[5][5][24];           // the fixed spare z contributes one hit
    Row group, pick;
    Arm source,target;
    set<Arm> images;
    long long embeddings=0;
    void constraints(){
        for(auto &x:badZ)for(auto &y:x)fill(begin(y),end(y),0);
        for(int i=0;i<5;i++)for(int j=i+1;j<5;j++)for(int k=j+1;k<5;k++)
            for(auto &row:bad[i][j][k])fill(begin(row),end(row),0);
        for(int a:source)for(int b:target){
            int hit[5]={};
            for(int i=0;i<5;i++){
                int x=entry(a,i),y=entry(b,group[i]);
                if(x!=4 && y!=4)hit[i]=send[x][y];
            }
            for(int i=0;i<5;i++)for(int j=i+1;j<5;j++)if(hit[i]&&hit[j]){
                for(int u=hit[i];u;u&=u-1){
                    int p=low(u);
                    if(a&b&(1<<20))badZ[i][j][p]|=hit[j];
                    for(int k=j+1;k<5;k++)if(hit[k]){
                        for(int v=hit[j];v;v&=v-1)
                            bad[i][j][k][p][low(v)]|=hit[k];
                    }
                }
            }
        }
    }
    void assign(int k){
        if(k==5){
            Arm image{};
            for(int r=0;r<16;r++){
                image[r]=source[r]&(1<<20);
                for(int i=0;i<5;i++){
                    int x=entry(source[r],i);
                    if(x!=4)image[r]|=1<<(4*group[i]+perms[pick[i]][x]);
                }
                for(int b:target)check(pc(image[r]&b)<=2,"invalid join");
            }
            sort(image.begin(),image.end());
            images.insert(image);
            ++embeddings;
            return;
        }
        int choices=(1<<24)-1;
        for(int i=0;i<k;i++){
            choices&=~badZ[i][k][pick[i]];
            for(int j=i+1;j<k;j++)
                choices&=~bad[i][j][k][pick[i]][pick[j]];
        }
        for(;choices;choices&=choices-1){
            pick[k]=low(choices);
            assign(k+1);
        }
    }
    void run(const Arm &a,const Arm &b){
        target=a; source=b;
        for(int p=0;p<24;p++)for(int x=0;x<4;x++)send[x][perms[p][x]]|=1<<p;
        group={0,1,2,3,4};
        do{constraints();assign(0);}while(next_permutation(group.begin(),group.end()));
    }
};

// A completion needs 41 mutually compatible six-sets on the 21 free points.
// Each color class is pairwise incompatible. Branch on a vertex if greedy
// coloring alone does not give a sufficient upper bound.
long long nodes=0;
int max_n=0;
bool clique(const vector<int> &V,int need){
    ++nodes;
    if(need<=0)return true;
    if(int(V.size())<need)return false;
    vector<vector<int>> colors;
    for(int a:V){
        size_t t=0;
        for(;t<colors.size();t++){
            bool can=true;
            for(int b:colors[t])if(pc(a&b)<=2){can=false;break;}
            if(can)break;
        }
        if(t==colors.size())colors.emplace_back();
        colors[t].push_back(a);
    }
    if(int(colors.size())<need)return false;
    // Consider the greatest color used by a clique and the unique member
    // of that color it uses. Every other member has a strictly lower color.
    for(int t=int(colors.size())-1;t>=need-1;t--){
        for(int a:colors[t]){
            vector<int> next;
            for(int j=0;j<t;j++)for(int b:colors[j])if(pc(a&b)<=2)next.push_back(b);
            if(clique(next,need-1))return true;
        }
    }
    return false;
}
bool compatible(int a,const Arm &b){
    for(int c:b)if(pc(a&c)>2)return false;
    return true;
}
void degree_order(vector<int> &v){
    vector<pair<int,int>> score;
    for(int a:v){
        int degree=0;for(int b:v)degree+=pc(a&b)<=2;
        score.emplace_back(-degree,a);
    }
    sort(score.begin(),score.end());
    for(size_t i=0;i<v.size();i++)v[i]=score[i].second;
}
void confirm_lower_bound(const Arm &a,const Arm &b,const vector<int> &trial){
    vector<int> blocks=trial;
    for(int x:a)blocks.push_back(x|(1<<21));
    for(int x:b)blocks.push_back(x|(1<<22));
    for(int i=0;i<5;i++)blocks.push_back((15<<(4*i))|(3<<21));
    check(blocks.size()==77,"lower witness size");
    for(size_t i=0;i<blocks.size();i++){
        check(pc(blocks[i])==6 && (blocks[i]>>23)==0,"lower witness block");
        for(size_t j=0;j<i;j++)
            check(pc(blocks[i]&blocks[j])<=2,"lower witness overlap");
    }
}
void verify_all(){
    long long total=0,distinct=0;
    bool positive=false;
    for(size_t i=0;i<roots.size();i++){
        const Arm &a=roots[i];
        vector<int> pool;
        for(int x=0;x<(1<<21);x++)if(pc(x)==6){
            bool ok=true;
            for(int c=0;c<5;c++)if(pc(x&(15<<(4*c)))>2)ok=false;
            if(ok && compatible(x,a))pool.push_back(x);
        }
        for(size_t j=i;j<roots.size();j++){
            Join join;
            join.run(a,roots[j]);
            total+=join.embeddings;
            distinct+=join.images.size();
            long long before=nodes;
            for(const Arm &b:join.images){
                vector<int> v;
                for(int x:pool)if(compatible(x,b))v.push_back(x);
                max_n=max(max_n,int(v.size()));
                degree_order(v);
                if(!positive && v.size()==312){
                    vector<int> trial;
                    for(int x:v)if(!(x>>20))trial.push_back(x);
                    if(trial.size()==40 && clique(trial,40)){
                        confirm_lower_bound(a,b,trial);
                        positive=true;
                    }
                }
                check(!clique(v,41),"a 41-clique exists");
            }
            cout<<"pair "<<i<<" "<<j<<" embeddings "<<join.embeddings
                <<" images "<<join.images.size()<<" calls "<<nodes-before<<endl;
        }
    }
    cout<<"Embeddings "<<total<<", distinct second arms "<<distinct
        <<", max residual size "<<max_n<<", calls "<<nodes<<endl;
    check(total==271838,"join totals");
    check(positive,"77-block positive control failed");
    cout<<"Control 37+40 found. No 37+41 completion."<<endl;
}
int main(){
    classify();
    check(links==2448 && pointed==46270 && roots.size()==12,"classification totals");
#ifdef REVERSE_ORDER
    reverse(roots.begin(),roots.end());
#endif
    verify_all();
    cout<<"PASS. CPU seconds "<<double(clock())/CLOCKS_PER_SEC<<endl;
}
