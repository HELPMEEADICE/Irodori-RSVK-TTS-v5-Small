// A cooperative matrix has implementation-defined component order. Check
// all fragment types used by the register kernels, in every participating
// subgroup, before enabling them. Integers 0..255 are exactly BF16.
layout(set=0,binding=0,std430) writeonly buffer FragmentProbe { uint fragmentOK[]; };
shared uint inputTags[128];
shared float resultTags[256];
void checkFragmentLayout(){
    for(uint i=gl_LocalInvocationIndex;i<128;i+=gl_WorkGroupSize.x){
        inputTags[i]=(floatBitsToUint(float(i*2))>>16)|floatBitsToUint(float(i*2+1));
        resultTags[i]=float(i);
        resultTags[i+128]=float(i+128);
    }
    barrier();
    coopmat<bfloat16_t,gl_ScopeSubgroup,16,16,gl_MatrixUseA> a;
    coopmat<bfloat16_t,gl_ScopeSubgroup,16,16,gl_MatrixUseB> b,bt;
    coopmat<float,gl_ScopeSubgroup,16,16,gl_MatrixUseAccumulator> c;
    coopMatLoad(a,inputTags,0,8,gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(b,inputTags,0,8,gl_CooperativeMatrixLayoutRowMajor);
    coopMatLoad(bt,inputTags,0,8,gl_CooperativeMatrixLayoutColumnMajor);
    coopMatLoad(c,resultTags,0,16,gl_CooperativeMatrixLayoutRowMajor);
    bool match=gl_SubgroupSize==32 && a.length()==8 && b.length()==8 && c.length()==8;
    uint lane=gl_SubgroupInvocationID;
    for(int j=0;j<min(a.length(),min(b.length(),c.length()));j++){
        uint e=uint(j);
        uint row=lane/4+8*(e/4), col=2*(lane%4)+8*(e/2%2)+e%2;
        float tag=float(row*16+col);
        // Matrix B holds the transposed coordinates of the A fragment.
        match=match && float(a[j])==tag && c[j]==tag
              && float(b[j])==float(col*16+row) && float(bt[j])==tag;
    }
    fragmentOK[gl_LocalInvocationIndex]=match?1u:0u;
}
