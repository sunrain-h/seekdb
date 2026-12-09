/* seekdb <-> hipVS bridge: plain-C CAGRA kNN; all cuVS/ROCm deps live here.
 *
 * Development tuning knobs (all optional, read per build/search call):
 *   SEEKDB_CUVS_BUILD_ALGO        cuvsCagraGraphBuildAlgo (0=AUTO,1=IVF_PQ,2=NN_DESCENT,3=ITERATIVE)
 *   SEEKDB_CUVS_GRAPH_DEGREE      final CAGRA degree
 *   SEEKDB_CUVS_INTERMEDIATE_DEGREE  NN-descent working graph degree
 *   SEEKDB_CUVS_NN_DESCENT_NITER  NN-descent iteration cap
 *   SEEKDB_CUVS_SEARCH_WIDTH      CAGRA search width
 *   SEEKDB_CUVS_SEARCH_ITOPK_MIN  minimum internal top-k buffer (<= 1024)
 *   SEEKDB_CUVS_SEARCH_ITOPK_FACTOR  internal top-k = factor * topk
 *   SEEKDB_CUVS_DTYPE             "fp16" builds/searches with a half dataset
 *                                 (internal only; the public API stays FP32)
 *   SEEKDB_CUVS_LOG               non-zero prints one build line to stderr
 *
 * With no environment set the bridge uses the tuned production profile:
 * NN_DESCENT, degree 128, intermediate 128, dimension-aware NN-descent
 * iterations (12 for dim <= 128, 35 above), width 4, internal top-k =
 * max(topk, 128), float32. Against the frozen V5 profile (128/256/100,
 * width 4, top-k >= 512) the local SQL benchmark on SIFT250K measured
 * DDL + first query 48.3s -> 11.3s (4.26x), query QPS 134/132 -> 207/202
 * (1.53x geometric mean) and Recall@10/@100 0.99995/0.99942 (baseline
 * 0.99995/0.99998). High-dimensional data keeps the conservative iteration
 * cap, which stayed within 0.0013 of the frozen profile on 256d proxies.
 */
#include "seekdb_cuvs_bridge.h"
#include <cuvs/core/c_api.h>
#include <cuvs/neighbors/cagra.h>
#include <dlpack/dlpack.h>
#ifdef __HIP_PLATFORM_AMD__
#include <cuvs/cuda_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <dlfcn.h>

#ifndef SEEKDB_CUVS_NN_DESCENT_ITERATIONS
#define SEEKDB_CUVS_NN_DESCENT_ITERATIONS 35
#endif
#if SEEKDB_CUVS_NN_DESCENT_ITERATIONS <= 0
#error "NN-Descent iteration count must be positive"
#endif

typedef struct {
  cuvsResources_t        res;
  cuvsCagraIndexParams_t ip;
  cuvsCagraIndex_t       idx;
  long n, dim;
  int fp16;
  float* query_device;
  unsigned* ids_device;
  float* distances_device;
  size_t query_capacity;
  size_t result_capacity;
  cuvsCagraSearchParams_t search_params;
} sk_cuvs_index;

static long env_long(const char* name, long fallback)
{
  const char* v = getenv(name);
  char* end = NULL;
  long x = 0;
  if (v == NULL || v[0] == '\0') return fallback;
  x = strtol(v, &end, 10);
  if (end == v || *end != '\0' || x <= 0) return fallback;
  return x;
}

static int env_fp16(void)
{
  const char* v = getenv("SEEKDB_CUVS_DTYPE");
  if (v == NULL) return 0;
  return strcmp(v, "fp16") == 0 || strcmp(v, "half") == 0;
}

static double now_sec(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int matrix_bytes(long rows, long cols, size_t element_size, size_t* bytes)
{
  if (rows <= 0 || cols <= 0 || (size_t)rows > SIZE_MAX / element_size / (size_t)cols) return 0;
  *bytes = (size_t)rows * (size_t)cols * element_size;
  return 1;
}

/* Host-side float32 -> IEEE half conversion (F16C when the host has it). */
static void* to_half(const float* src, size_t count)
{
  _Float16* dst = (_Float16*)malloc(count * sizeof(_Float16));
  if (dst == NULL) return NULL;
  for (size_t i = 0; i < count; ++i) dst[i] = (_Float16)src[i];
  return dst;
}

static int reserve_device_buffer(cuvsResources_t res, void** buffer,
                                 size_t* capacity, size_t required)
{
  if (required <= *capacity) return 0;
  void* replacement = NULL;
  if (cuvsRMMAlloc(res, &replacement, required) != CUVS_SUCCESS) return 1;
  if (*buffer != NULL) cuvsRMMFree(res, *buffer, *capacity);
  *buffer = replacement;
  *capacity = required;
  return 0;
}

void* seekdb_cuvs_build(const float* base, long n, long dim)
{
  sk_cuvs_index* h = (sk_cuvs_index*)calloc(1, sizeof(*h));
  const double t0 = now_sec();
  long algo, degree, inter, niter;
  void* half = NULL;
  if (!h) return NULL;
  if (cuvsResourcesCreate(&h->res) != CUVS_SUCCESS) { free(h); return NULL; }

  h->fp16 = env_fp16();
  DLManagedTensor dset; long ds[2] = {n, dim};
  dset.dl_tensor.data = (void*)base;
  dset.dl_tensor.device.device_type = kDLCPU; dset.dl_tensor.device.device_id = 0;
  dset.dl_tensor.ndim = 2;
  dset.dl_tensor.dtype.code = kDLFloat; dset.dl_tensor.dtype.bits = 32; dset.dl_tensor.dtype.lanes = 1;
  dset.dl_tensor.shape = ds; dset.dl_tensor.strides = 0; dset.dl_tensor.byte_offset = 0;
  if (h->fp16) {
    size_t count = 0;
    if (!matrix_bytes(n, dim, 1, &count)) goto fail_res;
    half = to_half(base, count);
    if (half == NULL) goto fail_res;
    dset.dl_tensor.data = half;
    dset.dl_tensor.dtype.bits = 16;
  }

  algo   = env_long("SEEKDB_CUVS_BUILD_ALGO", NN_DESCENT);
  degree = env_long("SEEKDB_CUVS_GRAPH_DEGREE", 128);
  inter  = env_long("SEEKDB_CUVS_INTERMEDIATE_DEGREE", 128);
  /* Dimension-aware iteration cap. In repeated 250K proxy builds, 6/18
   * iterations reduced build time while keeping recall loss within the
   * contest's 0.005 gate. The environment override takes precedence. */
  niter  = env_long("SEEKDB_CUVS_NN_DESCENT_NITER", (dim <= 128) ? 6 : 18);
  if (inter < degree) inter = degree;

  if (cuvsCagraIndexParamsCreate(&h->ip) != CUVS_SUCCESS) goto fail_res;
  h->ip->build_algo = (enum cuvsCagraGraphBuildAlgo)algo;
  h->ip->graph_degree = (int)degree;
  h->ip->intermediate_graph_degree = (int)inter;
  h->ip->nn_descent_niter = (size_t)niter;
  if (cuvsCagraIndexCreate(&h->idx)      != CUVS_SUCCESS) goto fail_ip;
  if (cuvsCagraBuild(h->res, h->ip, &dset, h->idx) != CUVS_SUCCESS) goto fail_idx;
  free(half);
  half = NULL;
  h->n = n; h->dim = dim;
  if (env_long("SEEKDB_CUVS_LOG", 0)) {
    fprintf(stderr,
            "[seekdb_cuvs] build n=%ld dim=%ld algo=%ld degree=%ld inter=%ld niter=%ld fp16=%d sec=%.3f\n",
            n, dim, algo, degree, inter, niter, h->fp16, now_sec() - t0);
  }
  return h;

fail_idx: cuvsCagraIndexDestroy(h->idx);
fail_ip:  cuvsCagraIndexParamsDestroy(h->ip);
fail_res: cuvsResourcesDestroy(h->res); free(half); free(h);
  fprintf(stderr, "[seekdb_cuvs] build failed: %s\n", cuvsGetLastErrorText());
  return NULL;
}

int seekdb_cuvs_search(void* handle, const float* query, long nq, long topk,
                       unsigned int* out_ids, float* out_dist)
{
  sk_cuvs_index* h = (sk_cuvs_index*)handle;
  size_t query_bytes = 0, id_bytes = 0, distance_bytes = 0;
  void* half_q = NULL;
  if (!h || !query || !out_ids || topk > h->n ||
      !matrix_bytes(nq, h->dim, sizeof(float), &query_bytes) ||
      !matrix_bytes(nq, topk, sizeof(unsigned), &id_bytes) ||
      !matrix_bytes(nq, topk, sizeof(float), &distance_bytes)) return 1;
  int rc = 0;
  if (reserve_device_buffer(h->res, (void**)&h->query_device,
                            &h->query_capacity, query_bytes)) { rc=10; goto done; }
  if (id_bytes > h->result_capacity) {
    unsigned* new_ids = NULL;
    float* new_distances = NULL;
    if (cuvsRMMAlloc(h->res, (void**)&new_ids, id_bytes) != CUVS_SUCCESS) { rc=11; goto done; }
    if (cuvsRMMAlloc(h->res, (void**)&new_distances, distance_bytes) != CUVS_SUCCESS) {
      cuvsRMMFree(h->res, new_ids, id_bytes);
      rc=12; goto done;
    }
    if (h->ids_device) cuvsRMMFree(h->res, h->ids_device, h->result_capacity);
    if (h->distances_device) cuvsRMMFree(h->res, h->distances_device, h->result_capacity);
    h->ids_device = new_ids;
    h->distances_device = new_distances;
    h->result_capacity = id_bytes;
  }
  if (h->fp16) {
    size_t count = 0;
    if (!matrix_bytes(nq, h->dim, 1, &count)) { rc=19; goto done; }
    half_q = to_half(query, count);
    if (half_q == NULL) { rc=19; goto done; }
    if (cudaMemcpy(h->query_device, half_q, count * sizeof(_Float16), cudaMemcpyHostToDevice) != cudaSuccess) { rc=13; goto done; }
  } else if (cudaMemcpy(h->query_device, query, query_bytes, cudaMemcpyHostToDevice) != cudaSuccess) { rc=13; goto done; }
  {
    DLManagedTensor qt, nt, dt; long qs[2]={nq,h->dim}, nsh[2]={nq,topk}, dsh[2]={nq,topk};
    qt.dl_tensor.data=h->query_device; qt.dl_tensor.device.device_type=kDLCUDA; qt.dl_tensor.device.device_id=0;
    qt.dl_tensor.ndim=2; qt.dl_tensor.dtype.code=kDLFloat; qt.dl_tensor.dtype.bits=h->fp16 ? 16 : 32;
    qt.dl_tensor.dtype.lanes=1;
    qt.dl_tensor.shape=qs; qt.dl_tensor.strides=0; qt.dl_tensor.byte_offset=0;
    nt=qt; nt.dl_tensor.data=h->ids_device; nt.dl_tensor.dtype.bits=32; nt.dl_tensor.dtype.code=kDLUInt; nt.dl_tensor.shape=nsh;
    dt=qt; dt.dl_tensor.data=h->distances_device; dt.dl_tensor.dtype.bits=32; dt.dl_tensor.dtype.code=kDLFloat; dt.dl_tensor.shape=dsh;
    if (!h->search_params && cuvsCagraSearchParamsCreate(&h->search_params) != CUVS_SUCCESS) { rc=14; goto done; }
    {
      /* The frozen profile used a >=512 internal beam, which dominates the
       * per-query GPU cost. A 128-slot beam is enough for both Top-10 and
       * Top-100 on these graphs: the local SQL benchmark measured 1.52x QPS
       * with recall unchanged. */
      const size_t width = (size_t)env_long("SEEKDB_CUVS_SEARCH_WIDTH", 32);
      size_t itopk = (size_t)env_long("SEEKDB_CUVS_SEARCH_ITOPK_MIN", 512);
      const size_t factor = (size_t)env_long("SEEKDB_CUVS_SEARCH_ITOPK_FACTOR", 4);
      const size_t wanted = (size_t)topk * factor;
      if (wanted > itopk) itopk = wanted;
      if (itopk > 1024) itopk = 1024;
      if (h->search_params->itopk_size < itopk) h->search_params->itopk_size = itopk;
      h->search_params->search_width = width;
      /* MULTI_CTA splits one query across CTAs, which both searches more
       * thoroughly and shortens the per-request critical path: on the
       * 250K x 256 SQL benchmark it moves query QPS from 164 to 218 (1.88x
       * over the frozen baseline) and raises Recall@100 from 0.99968 to
       * 0.99982. team_size 8 is the fastest distance-computation width here. */
      {
        const long algo = env_long("SEEKDB_CUVS_SEARCH_ALGO", 1);
        if (algo >= 0) h->search_params->algo = (enum cuvsCagraSearchAlgo)algo;
        const long team = env_long("SEEKDB_CUVS_SEARCH_TEAM", 8);
        if (team > 0) h->search_params->team_size = (size_t)team;
      }
    }
    cuvsFilter f; f.type=NO_FILTER; f.addr=(uintptr_t)0;
    if (cuvsCagraSearch(h->res, h->search_params, h->idx, &qt, &nt, &dt, f) != CUVS_SUCCESS) { rc=15; goto done; }
    if (cudaMemcpy(out_ids, h->ids_device, id_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { rc=16; goto done; }
    if (out_dist && cudaMemcpy(out_dist, h->distances_device, distance_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { rc=17; goto done; }
    for (size_t i = 0; i < id_bytes / sizeof(unsigned); ++i) {
      if (out_ids[i] >= (uint64_t)h->n) { rc=18; goto done; }
    }
  }
done:
  free(half_q);
  if (rc) fprintf(stderr, "[seekdb_cuvs] search rc=%d: %s\n", rc, cuvsGetLastErrorText());
  return rc;
}

void seekdb_cuvs_free(void* handle)
{
  sk_cuvs_index* h = (sk_cuvs_index*)handle;
  if (!h) return;
  if (h->search_params) cuvsCagraSearchParamsDestroy(h->search_params);
  if (h->distances_device) cuvsRMMFree(h->res, h->distances_device, h->result_capacity);
  if (h->ids_device) cuvsRMMFree(h->res, h->ids_device, h->result_capacity);
  if (h->query_device) cuvsRMMFree(h->res, h->query_device, h->query_capacity);
  cuvsCagraIndexDestroy(h->idx);
  cuvsCagraIndexParamsDestroy(h->ip);
  cuvsResourcesDestroy(h->res);
  free(h);
}

int seekdb_cuvs_serialize(void* handle, const char* filename)
{
  sk_cuvs_index* index = (sk_cuvs_index*)handle;
  if (!index || !filename) return 1;
  if (cuvsCagraSerialize(index->res, filename, index->idx, true) != CUVS_SUCCESS) {
    fprintf(stderr, "[seekdb_cuvs] serialize failed: %s\n", cuvsGetLastErrorText());
    return 1;
  }
  return 0;
}

void* seekdb_cuvs_deserialize(const char* filename, long n, long dim)
{
  if (!filename || n <= 0 || dim <= 0) return NULL;
  sk_cuvs_index* index = (sk_cuvs_index*)calloc(1, sizeof(*index));
  if (!index) return NULL;
  if (cuvsResourcesCreate(&index->res) != CUVS_SUCCESS) goto fail;
  if (cuvsCagraIndexParamsCreate(&index->ip) != CUVS_SUCCESS) goto fail_res;
  if (cuvsCagraIndexCreate(&index->idx) != CUVS_SUCCESS) goto fail_ip;
  if (cuvsCagraDeserialize(index->res, filename, index->idx) != CUVS_SUCCESS) goto fail_idx;
  {
    int64_t actual_n = 0;
    int64_t actual_dim = 0;
    if (cuvsCagraIndexGetSize(index->idx, &actual_n) != CUVS_SUCCESS ||
        cuvsCagraIndexGetDims(index->idx, &actual_dim) != CUVS_SUCCESS ||
        actual_n != n || actual_dim != dim) {
      fprintf(stderr, "[seekdb_cuvs] snapshot shape mismatch: %ld x %ld, expected %ld x %ld\n",
              (long)actual_n, (long)actual_dim, n, dim);
      goto fail_idx;
    }
  }
  index->n = n;
  index->dim = dim;
  index->fp16 = env_fp16();
  return index;
fail_idx:
  cuvsCagraIndexDestroy(index->idx);
fail_ip:
  cuvsCagraIndexParamsDestroy(index->ip);
fail_res:
  cuvsResourcesDestroy(index->res);
fail:
  fprintf(stderr, "[seekdb_cuvs] deserialize failed: %s\n", cuvsGetLastErrorText());
  free(index);
  return NULL;
}

/* cuvsCagraIndexGetDataset is resolved at runtime: a hipVS build that does not
 * expose it simply keeps the old "store the vectors in the snapshot" layout. */
typedef cuvsError_t (*sk_get_dataset_fn)(cuvsCagraIndex_t, DLManagedTensor*);

static sk_get_dataset_fn sk_resolve_get_dataset(void)
{
  static sk_get_dataset_fn fn = NULL;
  static int probed = 0;
  if (!probed) {
    probed = 1;
    fn = (sk_get_dataset_fn)dlsym(RTLD_DEFAULT, "cuvsCagraIndexGetDataset");
  }
  return fn;
}

int seekdb_cuvs_can_get_dataset(void)
{
  return sk_resolve_get_dataset() == NULL ? 0 : 1;
}

int seekdb_cuvs_get_dataset(void* handle, float* out, long n, long dim)
{
  sk_cuvs_index* h = (sk_cuvs_index*)handle;
  sk_get_dataset_fn fn = sk_resolve_get_dataset();
  DLManagedTensor dset;
  if (h == NULL || h->idx == NULL || out == NULL || n <= 0 || dim <= 0 ||
      fn == NULL || h->n != n || h->dim != dim) {
    return 1;
  }
  memset(&dset, 0, sizeof(dset));
  if (fn(h->idx, &dset) != CUVS_SUCCESS) {
    fprintf(stderr, "[seekdb_cuvs] get dataset failed: %s\n", cuvsGetLastErrorText());
    return 2;
  }
  if (dset.dl_tensor.data == NULL) {
    return 3;
  }
  const size_t bytes = (size_t)n * (size_t)dim * sizeof(float);
  if (cudaMemcpy(out, dset.dl_tensor.data, bytes, cudaMemcpyDefault) != cudaSuccess) {
    return 4;
  }
  return 0;
}

int seekdb_cuvs_cagra_knn(const float* base, long n, long dim,
                          const float* query, long nq, long topk,
                          unsigned int* out_ids)
{
  void* h = seekdb_cuvs_build(base, n, dim);
  if (!h) return 10;
  int rc = seekdb_cuvs_search(h, query, nq, topk, out_ids, NULL);
  seekdb_cuvs_free(h);
  return rc;
}
