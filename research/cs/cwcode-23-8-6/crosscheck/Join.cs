using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
class Join{
 public static int[][] all;
 static int[] A,B;
 static int[] three=new int[21*21*21],two=new int[21*21];
 static int[] triple=new int[125*125*24*24],pair=new int[25*25*24];
 static int[][] Ps=new int[24][];
 static int[] C=new int[5], P=new int[5], idx=new int[5];
 static int[] count=new int[256],index=new int[1<<24];
 static int[] code=new int[5*5*24*16];
 static long[] nodes=new long[6];
 static HashSet<string> set;
 static StreamWriter output;
 static int na,nb;
 static void perm(int[] p,int used,int k,int n,Action<int[]> f){
   if(k==n){f(p);return;}
   for(int a=0;a<n;a++)if((used&(1<<a))==0){p[k]=a;perm(p,used|(1<<a),k+1,n,f);}
 }
 static void init(){
   int i=0;
   perm(new int[4],0,0,4,x=>{Ps[i++]=(int[])x.Clone();});
   for(int j=0;j<24;j++)index[1<<j]=j;
   all=File.ReadAllLines("arms.txt").Select(s=>s.Split(' ').Select(int.Parse).ToArray()).ToArray();
 }
 static int pos(int b,int c){
   int v=(b>>(4*c))&15;
   if(v==0)return -1;
   return index[v];
 }
 static int map(int i,int a,int p,int b){
   return code[(((i*5+a)*24+p)*16)+b];
 }
 static void prepare(){
   Array.Clear(three,0,three.Length);Array.Clear(two,0,two.Length);
   foreach(int x in A){
    for(int i=0;i<20;i++)if((x&(1<<i))!=0)
    for(int j=0;j<20;j++)if(i!=j&&(x&(1<<j))!=0)
    for(int k=0;k<20;k++)if(i!=k&&j!=k&&(x&(1<<k))!=0)
      three[(i*21+j)*21+k]=1;
    if((x&(1<<20))!=0)for(int i=0;i<20;i++)if((x&(1<<i))!=0)
      for(int j=0;j<20;j++)if(i!=j&&(x&(1<<j))!=0)two[i*21+j]=1;
   }
   for(int i=0;i<5;i++)for(int a=0;a<5;a++)for(int p=0;p<24;p++)for(int b=0;b<16;b++){
      int v=pos(B[b],i);
      code[(((i*5+a)*24+p)*16)+b]=v<0?20:4*a+Ps[p][v];
   }
   int[,] forbid=new int[4,4];
   for(int p=0;p<24;p++)for(int i=0;i<4;i++)forbid[i,Ps[p][i]]|=1<<p;
   for(int i=0;i<5;i++)for(int j=i+1;j<5;j++)
   for(int a=0;a<5;a++)for(int d=0;d<5;d++)if(d!=a){
     for(int p=0;p<24;p++){
        int bad=0;
        for(int b=0;b<16;b++)if((B[b]&(1<<20))!=0){
          int v=pos(B[b],j);
          if(v<0)continue;
          int l=map(i,a,p,b)*21+4*d;
          for(int u=0;u<4;u++)if(two[l+u]!=0)bad|=forbid[v,u];
        }
        pair[(((i*5+j)*5+a)*5+d)*24+p]=0xffffff^bad;
     }
     for(int k=j+1;k<5;k++)for(int e=0;e<5;e++)if(e!=a&&e!=d){
       int anchor=((((i*5+j)*5+k)*125+(a*5+d)*5+e)*24)*24;
       for(int p=0;p<24;p++)for(int q=0;q<24;q++){
         int bad=0;
         for(int b=0;b<16;b++){
            int v=pos(B[b],k);if(v<0)continue;
            int x=map(i,a,p,b), y=map(j,d,q,b);
            int l=(21*x+y)*21+4*e;
            for(int u=0;u<4;u++)if(three[l+u]!=0)bad|=forbid[v,u];
         }
         triple[anchor+24*p+q]=0xffffff^bad;
       }
     }
   }
 }
 static void search(int k){
   nodes[k]++;
   if(k==5){
      int[] T=new int[16];
      for(int b=0;b<16;b++){
          int v=B[b]&(1<<20);
          for(int i=0;i<5;i++){
             int x=map(i,C[i],P[i],b); if(x<20)v|=1<<x;
          }
          T[b]=v;
          foreach(int w in A){int t=w&v;t&=t-1;t&=t-1;if(t!=0)throw new Exception();}
      }
      Array.Sort(T);string s=String.Join(" ",T);
      if(set.Add(s))output.WriteLine(na+" "+nb+" "+s);return;
   }
   int m=0xffffff;
   for(int i=0;i<k&&m!=0;i++){
      m&=pair[(((i*5+k)*5+C[i])*5+C[k])*24+P[i]];
      for(int j=i+1;j<k&&m!=0;j++)
        m&=triple[((((i*5+j)*5+k)*125+(C[i]*5+C[j])*5+C[k])*24+P[i])*24+P[j]];
   }
   while(m!=0){int bit=m&-m;m^=bit;P[k]=index[bit];search(k+1);}
 }
 public static void Main(string[] args){
    init();output=new StreamWriter("pairs"+args[0]+".txt");
    for(na=int.Parse(args[0]);na<=int.Parse(args[1]);na++)for(nb=na;nb<all.Length;nb++){
       Array.Clear(nodes,0,nodes.Length);A=all[na];B=all[nb];set=new HashSet<string>();
       prepare();perm(C,0,0,5,x=>search(0));output.Flush();
       Console.WriteLine("{0}-{1} {2} {3}",na,nb,string.Join(",",nodes),set.Count);
    }
    output.Close();
 }
}
