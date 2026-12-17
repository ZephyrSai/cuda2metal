# HeCBench results

[HeCBench](https://github.com/zjin-lcf/HeCBench) is a collection of 578 CUDA programs from many authors: simulations, image processing, cryptography, machine learning, sorting, and more. It was not written with this tool in mind, and nothing in it was changed.

Measured 17 December 2026 with cuda2metal 0.2.0 on an M4 Pro with macOS 26.7 and Xcode 27. The whole run takes a minute or two.

| Result | 0.1.0 | 0.2.0 |
|---|---|---|
| Translated, shaders compiled, host code compiled and linked | 319 | 360 (1,235 kernels) |
| Stopped with a message that names what needs a person | 33 | 32 |
| Failed because of a gap in cuda2metal | 57 | 93 |
| Need a GPU library that has no version here | 108 | 38 |
| Need a file or package that was not on the test machine: MPI, Boost, OpenMP, data headers... | 61 | 55 |

More programs fail on a gap than in 0.1.0 because 76 fewer stop earlier, at a missing library or file. Of the programs that get as far as a full translation, 360 of 485 build now; it was 319 of 409.

**These programs were compiled, not run.** "Built" means the translation is valid Metal and C++ and that shared structs have the same size on both sides. It does not prove the results are right; the programs in [tests/programs](../tests/programs) do that for the features they use.

## Repeat it

```bash
git clone --depth 1 https://github.com/zjin-lcf/HeCBench
python3 scripts/hecbench.py HeCBench/src --work /tmp/hec --json hec.json
```

Source files, include paths, macros and arguments come from each program's own Makefile. To try one program properly, with the safe mode on and every kernel compared with the CPU:

```bash
python3 -m cuda2metal check HeCBench/src/nbody-cuda --args 1000
```

The script also has a `--run` option that runs everything it built. It has not been used, and it should be used with care: other people's kernels can loop for ever, and on a Mac that can freeze the screen.

## Built

abacus, accuracy, ace, adam, addBiasResidualLayerNorm, adv, aes, affine, aidw, aligned-types, all-pairs-distance, amgmk, ans, aobench, asmooth, assert, asta, atan2, atomicAggregate, atomicIntrinsics, atomicReduction, attentionMergeState, axhelm, b+tree, background-subtract, backprop, base64e, bezier-surface, bgmv, bh, bha, bilateral, bincount, binomial, bitonic-sort, bitpacking, bitpermute, black-scholes, blas-gemm, blas-gemmBatched, blas-gemmEx, blas-gemmStridedBatched, bn, bonds, bscan, bsearch, bspline-vgh, btree, burger, bwt, car, cbsfil, cc, ccs, ced, cfd, channelShuffle, che, chemv, chi2, clenergy, clink, cmembench, cmp, cobahh, collision, colorwheel, columnarSolver, complex, compute-score, concat, concurrentKernels, condor, contract, conversion, convolutionSeparable, cooling, coordinates, crc64, cross, crs, d2q9-bgk, d3q19-bgk, dct8x8, ddbp, degrid, dense-embedding, depixel, deredundancy, dispatch, distort, divergence, doh, dslash, easyWave, ecdh, eigenvalue, entropy, epistasis, extrema, f16max, face, fdtd3d, fft, fhd, flame, flip, floydwarshall, floydwarshall2, fpc, fpdc, fsm, fwt, ga, gabor, gamma-correction, gaussian, gc, gd, geam, geglu, gelu, gemv, geodesic, gibbs, gis, glu, gmm, goulash, graphB+, groupnorm, grrt, gru, gru2, haccmk, hausdorff, heartwall, heat, heat2d, hellinger, henry, hexciton, histogram, hmm, hogbom, hotspot, hotspot3D, hungarian, hwt1d, hybridsort, hypterm, idivide, interleave, inversek2j, is, ising, iso2dfd, jaccard, jacobi, jacobian, jenkins-hash, kalman, kclique, kda, keccaktreehash, keogh, kernelLaunch, kmc, knn, kurtosis, laghos-force, lanczos, langevin, laplace, laplace3d, lavaMD, layout, lci, lda, ldpc, lfib4, libor, lid-driven-cavity, lif, linearprobing, log2, logprob, lombscargle, loopback, lrn, lsqt, lud, lulesh, lzss, mallocFree, mandelbrot, marchingCubes, mask, match, matern, matrix-rotate, maxFlops, maxpool3d, mcpr, md, md5hash, mdh, meanshift, memcpy, memtest, merge, mergeVS, metropolis, michalewicz, minibude, minimap2, minimod, minkowski, mis, mixbench, mnist, moe-sum, morphology, mpc, mr, mrc, mrg32k3a, msm, mt, multimaterial, multinomial, murmurhash3, myocyte, nbody, ne, nlll, nms, nn, norm2, nqueen, ntt, nw, opticalFlow, overlap, overlay, p2p, p4, page-rank, particle-diffusion, particlefilter, particles, pathfinder, pcc, perlin, permutate, perplexity, phmm, pnpoly, pns, pointerchase, pointwise, pool, popcount, present, projectile, pso, putget, qem, qrg, qtclustering, quant3MatMul, quantAQLM, quicksort, radixsort, rainflow, rayleighBenardConvection, reaction, resize, resnet-kernels, reverse, rfs, ring, rmsnorm-rope, rng-wallace, rodrigues, romberg, rsc, rtm8, rushlarsen, s3d, s8n, sa, sampling, scan, scan2, scatterAdd, scatterThrust, scel, schur-complement, score, sdma, secp256k1, segment-reduce, segment-reduce2, sheath, shmembench, shuffle, silu, simpleMultiDevice, simplemoc, slit, snake, sobel, sobol, sort, sosfil, split, spm, srad, ss, sssp, stddev, stencil1d, stencil3d, storeKVCache, streamCreateCopyDestroy, streamPriority, su3, surfel, svd3x3, svt, tensorT, thomas, threadcpy, threadfence, tissue, tonemapping, tpacf, tqs, triad, tridiagonal, tsa, tsp, upsample, urng, vadd, vanGenuchten, vmc, vol2col, vote, voxelization, wedford, wenofv, winograd, word2vec, wyllie, zerocopy, zeropoint, zmddft, zoom

## Needs a person

| Program | Message |
|---|---|
| aop | C2M117 atomicAdd on double |
| atomicCAS | C2M116 atomicCAS |
| atomicCost | C2M117 atomicAdd on double |
| atomicPerf | C2M117 atomicAdd on double |
| bitcracker | C2M106 asm |
| blockAccess | C2M102 BlockLoad derives from Uninitialized<LoadInternal<value-parameter-0-3, 0>::TempStorage>; C2M102 BlockStore derives from Uninitialized<StoreInternal<value |
| blockexchange | C2M102 BlockLoad derives from Uninitialized<LoadInternal<value-parameter-0-3, 0>::TempStorage>; C2M102 BlockStore derives from Uninitialized<StoreInternal<value |
| ccsd-trpdrv | C2M117 atomicAdd on double |
| dpid | C2M111 Local needs threadIdx, blockIdx but is not called with plain parentheses |
| dwconv | C2M102 GenericPackedTensorAccessor derives from GenericPackedTensorAccessorBase<type-parameter-0-0, value-parameter-0-1, template-parameter-0-2, type-parameter- |
| expdist | C2M117 atomicAdd on double |
| feynman-kac | C2M117 atomicAdd on double |
| fresnel | C2M112 Fresnel_Sine_Integral is declared here but defined in another file |
| gpp | C2M117 atomicAdd on double |
| grep | C2M103 device memory and threadgroup memory; C2M103 threadgroup memory and device memory |
| gsplat4d | C2M103 threadgroup memory or device memory, depending on a condition |
| hadamard | C2M118 cilog2 |
| hisparse | C2M106 asm |
| kiss | C2M112 __builtin_expect is declared here but defined in another file |
| langford | C2M104 atomicAdd returns a value that is used |
| lebesgue | C2M116 atomicCAS |
| mcmd | C2M117 atomicAdd on double |
| merkle | C2M112 merge is declared here but defined in another file |
| minisweep | C2M117 atomicAdd on double |
| muon | C2M113 mom_step(...) |
| quantBnB | C2M102 BlockLoad derives from Uninitialized<LoadInternal<value-parameter-0-3, 0>::TempStorage>; C2M102 BlockStore derives from Uninitialized<StoreInternal<value |
| randomAccess | C2M116 atomicXor |
| scatter | C2M116 atomicCAS; C2M117 atomicAdd on double |
| sundials | C2M116 atomicCAS; C2M117 atomicAdd on double |
| tensorAccessor | C2M102 TensorAccessor derives from TensorAccessorBase<type-parameter-0-0, value-parameter-0-1, template-parameter-0-2, type-parameter-0-3>; C2M102 TensorAccesso |
| unfold | C2M115 unfold_backward_elementwise_kernel |
| warpexchange | C2M102 BlockLoad derives from Uninitialized<LoadInternal<value-parameter-0-3, 0>::TempStorage>; C2M102 BlockStore derives from Uninitialized<StoreInternal<value |

## Gaps in cuda2metal

The first error for each. Fixes are welcome.

| Program | Error |
|---|---|
| adamw | cuda2metal_device.h:383:69: type 'Max' does not provide a call operator |
| adjacent | no template named 'BlockAdjacentDifference' in namespace 'cub' |
| asyncAllocation | unknown type name 'cudaMemPool_t' |
| atomicSystemWide | use of undeclared identifier 'atomicAnd_system' |
| attention | no member named 'meta_group_rank' in 'cooperative_groups::thread_block_tile<32>' |
| attention-paged | main.metal:380:9: assigning to 'float2' (vector of 2 'float' values) from incompatible type 'const device Q_vec' (aka 'const device bf16_8_t |
| attentionMultiHead | cuda2metal_device.h:383:69: type 'Max' does not provide a call operator |
| attentionMultiHeadKVCache | use of undeclared identifier 'make_bfloat162' |
| babelstream | implicit instantiation of undefined template 'std::basic_stringstream<char>' |
| bfs | use of undeclared identifier 'compare_results' |
| blas-dot | use of undeclared identifier 'cublasDotEx' |
| blas-groupgemm | use of undeclared identifier 'cublasGemmGroupedBatchedEx' |
| bsc | unknown type name 'cudaLaunchAttribute' |
| bsw | driver.metal:13:9: expected unqualified-id |
| chacha20 | main.metal:113:56: cannot initialize a parameter of type 'device uint8_t *' (aka 'device unsigned char *') with an rvalue of type 'uint8_t * |
| channelSum | main.metal:13:12: no matching conversion for functional-style cast from 'threadgroup cub::BlockReduce<int, 8, cub::BLOCK_REDUCE_WARP_REDUCTI |
| clock | main.metal:10:12: unknown type name 'clock_t' |
| cm | use of undeclared identifier 'chdir' |
| convolution1D | main.metal:20:28: use of undeclared identifier 'mask' |
| crossEntropy | main.metal:76:66: reference to overloaded function could not be resolved; did you mean to call it? |
| curlcurl | use of undeclared identifier 'cublasDgemmBatched_64' |
| damage | no matching function for call to 'LCG_random_double' |
| debayer | unknown type name 'INLINE' |
| dp | no member named 'par_unseq' in namespace 'std::execution' |
| dp4a | use of undeclared identifier '__dp4a' |
| dropout | main.metal:15:19: no template named 'pair' in namespace 'std' |
| egs | definition of type 'stack_t' conflicts with typedef of the same name |
| eikonal | StructuredEikonal.cpp:87:5: use of undeclared identifier 'cudaFree' |
| ert | kernel.h:40:90: no matching function for call to 'value_name' |
| f16atomic | no matching function for call to 'atomicAdd' |
| f16sp | use of undeclared identifier 'cublasDotEx_64' |
| filter | no member named 'shfl' in 'cooperative_groups::coalesced_group' |
| fluidSim | kernels.metal:11:1: typedef redefinition with different types ('struct int8' vs '__Reserved_Name__Do_not_use_int8') |
| fma | main.metal:99:70: reference to overloaded function could not be resolved; did you mean to call it? |
| frna | frna.cpp:229:3: no matching function for call to 'init_w5_and_w3' |
| gels | use of undeclared identifier 'cublasCgelsBatched' |
| gerbil | no matching function for call to 'cudaMemGetInfo' |
| graphExecution | unknown type name 'cudaGraph_t' |
| gsplat3d | no member named 'group_index' in 'cooperative_groups::thread_block' |
| hadamard-fp4 | unknown type name '__half_raw' |
| index-shuffle | use of undeclared identifier 'cudaLaunchCooperativeKernel' |
| intrinsics-cast | use of undeclared identifier '__double2uint_rd' |
| intrinsics-simd | use of undeclared identifier '__vabs2' |
| kmeans | unknown type name 'str' |
| layernorm | no member named 'meta_group_rank' in 'cooperative_groups::thread_block_tile<32>' |
| logic-rewrite | no matching function for call to 'cudaGetErrorString' |
| ludb | use of undeclared identifier 'cublasSgetrfBatched' |
| mace | no matching function for call to 'llrint' |
| matrixT | main.cpp:239:18: incompatible function pointer types assigning to 'void (*)(float *__restrict, const float *__restrict, int, int)' from 'voi |
| megablocks | use of undeclared identifier 'cublasGemmGroupedBatchedEx' |
| minmax | no matching function for call to 'minmax_element' |
| moe-align | use of undeclared identifier 'assert' |
| mtf | no member named 'cout' in namespace 'std' |
| mxfp4 | use of undeclared identifier '__bfloat162int_rn' |
| nbnxm | main.metal:40:36: no template named 'remove_cv_t' in namespace 'std'; did you mean simply 'remove_cv_t'? |
| nonzero | no member named 'TransformInputIterator' in namespace 'cub' |
| nosync | use of undeclared identifier 'THRUST_VERSION' |
| oziMMU | main.metal:91:17: no matching constructor for initialization of 'f64' |
| pad | partitioner.h:147:31: use of undeclared identifier 'blockIdx' |
| pitch | use of undeclared identifier 'cudaMalloc3D' |
| prefetch | unknown type name 'cudaMemLocation' |
| prna | prna.cpp:250:3: no matching function for call to 'init_w5_and_w3' |
| relu | use of undeclared identifier '__hgt2' |
| reverse2D | redefinition of 'IOType<unsigned long long, 1>' |
| rmsnorm | main.metal:65:35: pointer type must have explicit address space qualifier |
| rmsnorm-quant | main.metal:143:35: pointer type must have explicit address space qualifier |
| rotary | no viable overloaded '=' |
| rowwiseMoments | no viable overloaded '=' |
| rsbench | simulation.metal:125:29: pointer type must have explicit address space qualifier |
| rsmt | main.metal:253:6: redefinition of 'cnt' with a different type: 'ID' (aka 'short') vs 'threadgroup int (&)[3][512]' |
| sc | partitioner.h:147:31: use of undeclared identifier 'blockIdx' |
| scan3 | no matching function for call to object of type 'Sum' |
| segsort | functions that differ only in their return type cannot be overloaded |
| simpleSpmv | mv.h:6:27: unknown type name 'size_t'; did you mean 'std::size_t'? |
| softmax | no member named 'meta_group_rank' in 'cooperative_groups::thread_block_tile<32>' |
| softmax-fused | main.metal:220:54: assigning to 'bfloat' from incompatible type 'float' |
| softmax-online | no member named 'meta_group_rank' in 'cooperative_groups::thread_block_tile<32>' |
| sortKV | no matching function for call to 'shuffle' |
| sph | fluid.metal:94:21: conditional expression is ambiguous; 'bool' can be converted to 'f64' and vice versa |
| ssim | use of undeclared identifier 'CUDART_NAN' |
| ssm | no matching member function for call to 'InclusiveScan' |
| sss | use of undeclared identifier 'lgammaf_r' |
| stiff-ode | main.metal:466:22: use of undeclared identifier 'kTileLd' |
| streamOrderedAllocation | unknown type name 'cudaMemPool_t' |
| streamcluster | unknown type name 'pthread_barrier_t' |
| sw4ck | invalid operands to binary expression ('std::istringstream' (aka 'basic_istringstream<char>') and 'std::string' (aka 'basic_string<char>')) |
| tbe | no matching function for call to 'atomicAdd' |
| topk | no type named 'Traits' in namespace 'cub' |
| tsne | use of undeclared identifier 'fdividef' |
| wlcpow | main.metal:33:80: redefinition of default argument |
| wordcount | linker command failed with exit code 1 (use -v to see invocation) |
| wsm5 | macro name must be an identifier |
| xsbench | no matching function for call to 'pick_mat' |
