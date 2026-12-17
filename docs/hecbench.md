# HeCBench results

[HeCBench](https://github.com/zjin-lcf/HeCBench) is a collection of 578 CUDA programs from many authors: simulations, image processing, cryptography, machine learning, sorting, and more. It was not written with this tool in mind, and nothing in it was changed.

Measured 17 December 2026 with cuda2metal 0.1.0 at HeCBench commit `15fdcde`, on an M4 Pro with macOS 26.7 and Xcode 27. The whole run takes a minute or two.

| Result | Programs |
|---|---|
| Translated, shaders compiled, host code compiled and linked | 319 (1089 kernels) |
| Stopped with a message that names what needs a person | 33 |
| Failed because of a gap in cuda2metal | 57 |
| Need a GPU library: cuBLAS, cuFFT, Thrust, CUB, cooperative groups... | 108 |
| Need a file or package that was not on the test machine: MPI, Boost, OpenMP, data headers... | 61 |

**These programs were compiled, not run.** "Built" means the translation is valid Metal and C++ and that shared structs have the same size on both sides. It does not prove the results are right; the programs in [tests/programs](../tests/programs) do that for the features they use. Many HeCBench programs check themselves, so running them is the obvious next step. The script has a `--run` option that does it and sorts the output into verified, wrong and unclear; it has not been used for this page.

## Repeat it

```bash
git clone --depth 1 https://github.com/zjin-lcf/HeCBench
python3 scripts/hecbench.py HeCBench/src --work /tmp/hec --json hec.json
python3 scripts/hecbench.py HeCBench/src --work /tmp/hec --json hec.json --only nbody-cuda,bfs-cuda --run
```

Source files, include paths, macros and arguments come from each program's own Makefile.

## Built

abacus, ace, adam, addBiasResidualLayerNorm, adv, aes, affine, aidw, aligned-types, amgmk, aobench, asmooth, assert, asta, atan2, atomicAggregate, atomicIntrinsics, atomicReduction, attentionMergeState, b+tree, background-subtract, backprop, base64e, bezier-surface, bh, bha, bilateral, bincount, binomial, bitonic-sort, bitpacking, bitpermute, black-scholes, bn, bonds, bscan, bsearch, bspline-vgh, btree, burger, bwt, car, cbsfil, cc, ccs, ced, cfd, channelShuffle, che, chemv, chi2, clenergy, clink, cmembench, cmp, collision, colorwheel, columnarSolver, complex, compute-score, concat, concurrentKernels, condor, contract, conversion, convolutionSeparable, cooling, crc64, cross, crs, d2q9-bgk, d3q19-bgk, dct8x8, ddbp, degrid, dense-embedding, depixel, deredundancy, dispatch, distort, divergence, doh, dslash, easyWave, ecdh, eigenvalue, entropy, epistasis, extrema, f16max, fdtd3d, fft, fhd, flame, flip, floydwarshall, floydwarshall2, fpc, fpdc, fsm, fwt, ga, gabor, gamma-correction, gaussian, gc, geglu, gemv, geodesic, gis, glu, gmm, goulash, graphB+, grrt, gru, gru2, haccmk, hausdorff, heat, heat2d, hellinger, henry, hexciton, histogram, hmm, hogbom, hotspot, hotspot3D, hungarian, hwt1d, hybridsort, hypterm, idivide, interleave, inversek2j, is, iso2dfd, jaccard, jacobi, jacobian, jenkins-hash, kalman, kclique, kda, keccaktreehash, keogh, kernelLaunch, knn, laghos-force, lanczos, langevin, laplace3d, lavaMD, layout, lci, lda, ldpc, lfib4, libor, lid-driven-cavity, lif, linearprobing, log2, logprob, lombscargle, loopback, lrn, lsqt, lud, lulesh, mallocFree, mandelbrot, marchingCubes, mask, match, matern, matrix-rotate, maxFlops, maxpool3d, mcpr, md, md5hash, mdh, meanshift, memcpy, memtest, merge, mergeVS, metropolis, michalewicz, minibude, minimap2, minkowski, mis, mixbench, mnist, moe-sum, morphology, mpc, mr, mrc, msm, mt, multimaterial, murmurhash3, myocyte, nbody, ne, nlll, nn, nqueen, ntt, nw, overlap, overlay, p2p, p4, page-rank, particle-diffusion, particlefilter, particles, pathfinder, perlin, permutate, perplexity, phmm, pnpoly, pns, pointerchase, pointwise, pool, popcount, present, projectile, pso, putget, qem, qrg, qtclustering, quantAQLM, quicksort, radixsort, rainflow, reaction, resize, resnet-kernels, reverse, rfs, ring, rmsnorm-rope, rng-wallace, rodrigues, romberg, rsc, rtm8, rushlarsen, s8n, sampling, scan, scan2, scatterAdd, schur-complement, score, sdma, secp256k1, sheath, shmembench, shuffle, silu, simpleMultiDevice, simplemoc, snake, sobel, sobol, sosfil, split, spm, srad, ss, sssp, stddev, stencil1d, stencil3d, storeKVCache, streamCreateCopyDestroy, streamPriority, surfel, svd3x3, svt, tensorT, thomas, threadcpy, threadfence, tissue, tonemapping, tpacf, tqs, triad, tridiagonal, tsa, tsp, upsample, urng, vadd, vanGenuchten, vmc, vol2col, vote, voxelization, wedford, wenofv, winograd, word2vec, wyllie, zerocopy, zeropoint, zmddft, zoom

## Needs a person

| Program | Message |
|---|---|
| aop | C2M117 atomicAdd on double |
| atomicCAS | C2M116 atomicCAS |
| atomicCost | C2M117 atomicAdd on double |
| atomicPerf | C2M117 atomicAdd on double |
| bitcracker | C2M106 asm |
| blockAccess | C2M102 BlockLoad has a base class; C2M102 BlockStore has a base class |
| cobahh | C2M110 cobahh binds 44 buffers |
| dpid | C2M111 Local needs threadIdx, blockIdx but is not called with plain parentheses |
| dwconv | C2M102 GenericPackedTensorAccessor has a base class |
| expdist | C2M117 atomicAdd on double |
| face | C2M114 argument d_scaled_rectangles_array of filter_kernel |
| feynman-kac | C2M117 atomicAdd on double |
| fresnel | C2M112 Fresnel_Sine_Integral is declared here but defined in another file |
| gpp | C2M117 atomicAdd on double |
| grep | C2M103 device memory and threadgroup memory; C2M103 threadgroup memory and device memory |
| gsplat4d | C2M112 __syncthreads_count; C2M103 threadgroup memory or device memory, depending on a condition |
| hadamard | C2M118 cilog2 |
| heartwall | C2M110 hw binds 33 buffers |
| hisparse | C2M110 hisparse_resolve_residency_kernel binds 38 buffers; C2M106 asm |
| kiss | C2M112 __builtin_expect is declared here but defined in another file |
| langford | C2M104 atomicAdd returns a value that is used |
| lebesgue | C2M116 atomicCAS |
| mcmd | C2M117 atomicAdd on double |
| merkle | C2M112 merge is declared here but defined in another file |
| minimod | C2M110 target_inner_3d_kernel binds 36 buffers; C2M110 target_pml_3d_kernel binds 36 buffers |
| minisweep | C2M117 atomicAdd on double |
| nms | C2M112 __syncthreads_and |
| quantBnB | C2M102 BlockLoad has a base class; C2M102 BlockStore has a base class |
| randomAccess | C2M116 atomicXor |
| scatter | C2M116 atomicCAS; C2M117 atomicAdd on double |
| sundials | C2M116 atomicCAS; C2M117 atomicAdd on double |
| tensorAccessor | C2M102 TensorAccessor has a base class; C2M102 GenericPackedTensorAccessor has a base class |
| unfold | C2M115 unfold_backward_elementwise_kernel |

## Gaps in cuda2metal

The first error for each. Fixes are welcome.

| Program | Error |
|---|---|
| asyncAllocation | unknown type name 'cudaMemPool_t' |
| atomicSystemWide | use of undeclared identifier 'atomicAnd_system' |
| attention-paged | main.metal:380:9: assigning to 'float2' (vector of 2 'float' values) from incompatible type 'const device Q_vec' (aka 'const device bf16_8_t |
| axhelm | linker command failed with exit code 1 (use -v to see invocation) |
| babelstream | implicit instantiation of undefined template 'std::basic_stringstream<char>' |
| bfs | use of undeclared identifier 'compare_results' |
| bsc | unknown type name 'cudaLaunchAttribute' |
| bsw | driver.metal:13:9: expected unqualified-id |
| chacha20 | main.metal:113:56: cannot initialize a parameter of type 'device uint8_t *' (aka 'device unsigned char *') with an rvalue of type 'uint8_t * |
| clock | main.metal:10:12: unknown type name 'clock_t' |
| cm | use of undeclared identifier 'chdir' |
| convolution1D | main.metal:20:28: use of undeclared identifier 'mask' |
| crossEntropy | main.metal:76:66: reference to overloaded function could not be resolved; did you mean to call it? |
| debayer | unknown type name 'INLINE' |
| egs | definition of type 'stack_t' conflicts with typedef of the same name |
| eikonal | StructuredEikonal.cpp:87:5: use of undeclared identifier 'cudaFree' |
| ert | kernel.h:40:90: no matching function for call to 'value_name' |
| f16atomic | no matching function for call to 'atomicAdd' |
| fluidSim | kernels.metal:11:1: typedef redefinition with different types ('struct int8' vs '__Reserved_Name__Do_not_use_int8') |
| fma | main.metal:99:70: reference to overloaded function could not be resolved; did you mean to call it? |
| frna | frna.cpp:229:3: no matching function for call to 'init_w5_and_w3' |
| gelu | reference.h:9:26: use of undeclared identifier '__hadd2'; did you mean '__half2'? |
| hadamard-fp4 | unknown type name '__half_raw' |
| index-shuffle | use of undeclared identifier 'cudaLaunchCooperativeKernel' |
| intrinsics-cast | use of undeclared identifier '__double2uint_rd' |
| intrinsics-simd | use of undeclared identifier '__vabs2' |
| kmeans | unknown type name 'str' |
| lut-gemm | use of overloaded operator '*' is ambiguous (with operand types 'float' and '__half') |
| mxfp4 | use of undeclared identifier '__bfloat162int_rn' |
| nbnxm | main.metal:40:20: no template named 'is_pointer' in namespace 'std'; did you mean simply 'is_pointer'? |
| pad | partitioner.h:147:31: use of undeclared identifier 'blockIdx' |
| pitch | use of undeclared identifier 'cudaMalloc3D' |
| prefetch | unknown type name 'cudaMemLocation' |
| prna | prna.cpp:250:3: no matching function for call to 'init_w5_and_w3' |
| quant3MatMul | main.metal:119:8: use of undeclared identifier '__int2half_rn'; did you mean '__float2half_rn'? |
| relu | use of undeclared identifier '__hgt2' |
| reverse2D | redefinition of 'IOType<unsigned long long, 1>' |
| rmsnorm | main.metal:65:35: pointer type must have explicit address space qualifier |
| rmsnorm-quant | main.metal:143:35: pointer type must have explicit address space qualifier |
| rsbench | simulation.metal:125:29: pointer type must have explicit address space qualifier |
| rsmt | main.metal:253:6: redefinition of 'cnt' with a different type: 'ID' (aka 'short') vs 'threadgroup int (&)[3][512]' |
| s3d | S3D.metal:41:12: call to 'exp10' is ambiguous |
| sc | partitioner.h:147:31: use of undeclared identifier 'blockIdx' |
| segsort | functions that differ only in their return type cannot be overloaded |
| simpleSpmv | mv.h:6:27: unknown type name 'size_t'; did you mean 'std::size_t'? |
| softmax-fused | main.metal:220:54: assigning to 'bfloat' from incompatible type 'float' |
| sph | fluid.metal:94:21: conditional expression is ambiguous; 'bool' can be converted to 'f64' and vice versa |
| sss | use of undeclared identifier 'lgammaf_r' |
| stiff-ode | main.metal:466:22: use of undeclared identifier 'kTileLd' |
| streamOrderedAllocation | unknown type name 'cudaMemPool_t' |
| streamcluster | unknown type name 'pthread_barrier_t' |
| sw4ck | invalid operands to binary expression ('std::istringstream' (aka 'basic_istringstream<char>') and 'std::string' (aka 'basic_string<char>')) |
| tbe | no matching function for call to 'atomicAdd' |
| twell | "TwELL requires the sm_90a architecture-specific target for WGMMA/TMA. Rebuild with -gencode arch=compute_90a,code=sm_90a (not plain compute |
| wlcpow | main.metal:33:80: redefinition of default argument |
| wsm5 | macro name must be an identifier |
| xsbench | no matching function for call to 'pick_mat' |
