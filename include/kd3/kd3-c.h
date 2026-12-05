/// @file kd3-c.h
/// @author karurochari
/// @brief C header for a configurable kd-tree instance
/// Use the preprocessor defines below to configure before including.
/// @date 2026-05-06
/// 
/// @copyright Copyright (c) 2026

#ifndef KD3_NS
#   define KD3_NS kd3
#   pragma once
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include "version.h"

#define KD3$_1(ns, x) ns ## _ ## x
#define KD3$_2(ns, x) KD3$_1(ns,x)

#define KD3$(x) KD3$_2(KD3_NS,x)

#if defined(__cplusplus)
#   define KD3_C_CONSTEXPR inline constexpr
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L
#   define KD3_C_CONSTEXPR static constexpr
#else
#   define KD3_C_CONSTEXPR static const
#endif

KD3_C_CONSTEXPR int KD3$(version_major) = KD3_VERSION_MAJOR;
KD3_C_CONSTEXPR int KD3$(version_minor) = KD3_VERSION_MINOR;
KD3_C_CONSTEXPR int KD3$(version_patch) = KD3_VERSION_PATCH;
KD3_C_CONSTEXPR char KD3$(version_string)[] = KD3_VERSION_STRING;

#undef KD3_C_CONSTEXPR
#undef KD3_VERSION_MAJOR
#undef KD3_VERSION_MINOR
#undef KD3_VERSION_PATCH
#undef KD3_VERSION_STRING

#ifdef __cplusplus
extern "C" {
#endif

#ifndef KD3_DIMENSIONS
#   define KD3_DIMENSIONS 3
#endif

#ifndef KD3_SIMD_PARALLELISM
    #if defined(__AVX512F__)
        #define  KD3_SIMD_PARALLELISM  16
    #elif defined(__AVX2__) || defined(__AVX__)
        #define  KD3_SIMD_PARALLELISM 8
    #elif defined(__SSE4_2__) || defined(__SSE2__)
        #define  KD3_SIMD_PARALLELISM 4
    #else
        #define  KD3_SIMD_PARALLELISM 1
    #endif
#endif

#ifndef KD3_BASE_TYPE
#   define KD3_BASE_TYPE float
#endif

#ifndef KD3_DISTANCE_TYPE
#   define KD3_DISTANCE_TYPE float
#endif

#ifndef KD3_PAYLOAD_TYPE
#   define KD3_PAYLOAD_TYPE uint32_t
#endif

#ifndef KD3_LEAF_SIZE
#   define KD3_LEAF_SIZE 32 //TODO: actually it should depend on KD3_SIMD_PARALLELISM
#endif

#ifndef KD3_HAS_PAYLOAD
#   define KD3_HAS_PAYLOAD INDEX
#endif

#ifndef KD3_HAS_AABB
#   define KD3_HAS_AABB 1
#endif

#ifndef KD3_THRES_THREAD
#   define KD3_THRES_THREAD 10000
#endif

#ifndef KD3_MAX_STACK_DEPTH
#   define KD3_MAX_STACK_DEPTH (48*2)
#endif

typedef KD3_BASE_TYPE     KD3$(scalar_t);
typedef KD3_DISTANCE_TYPE KD3$(distance_t);
typedef KD3_PAYLOAD_TYPE  KD3$(payload_t);

/// @brief Error states which can be returned by the library.
typedef enum  {
    KD3$(Ok),
    KD3$(EmptyInput),
    KD3$(EmptyContainer),
    KD3$(NotSupported),
    KD3$(NotImplemented),
    KD3$(NotFound),
    KD3$(InsufficientStorage),
    KD3$(OutOfMemory)
} KD3$(error_t);

/// @brief Matching kd3::Point
typedef struct {
    KD3$(scalar_t) coords[KD3_DIMENSIONS];
    KD3$(payload_t) payload_id;
} KD3$(point_t);

/// @brief Matching kd3::KnnResult
typedef struct {
    KD3$(distance_t) dist_sq;
    KD3$(payload_t)  payload_id;
} KD3$(knn_result_t);

/// @brief Matching kd3::RayHit
typedef struct{ 
    KD3$(scalar_t)  t;
    KD3$(payload_t) payload_id;
} KD3$(ray_hit_t);

/// @brief Configuration for runtime GLSL shader generation.
/// Fields match kd3::GlslConfigDyn; see glsl.hpp for details.
typedef struct {
    const char        *prefix;
    uint32_t           binding_vals;
    uint32_t           binding_dims;
    uint32_t           binding_bks;
    uint32_t           binding_boxes;
    uint32_t           max_k;
    uint32_t           D;
    uint32_t           leaf_size;
    int32_t            has_payload;  /* 0=NONE, 1=INDEX, 2=OTHER */
    int32_t            has_aabb;     /* 0 = off, 1 = on */
    uint32_t           max_stack_depth;
    uint32_t           simd_parallelism;
    uint32_t           bucket_align_words;      /* 0 = derive from simd_parallelism */
    int32_t            split_dims_as_u32_pairs; /* 0 = off, 1 = on */
    float              ray_eps;                 /* exact-ray epsilon when radius is 0 */
} KD3$(glsl_config_t);

/// @brief Opaque handle to a built kd-tree
typedef struct KD3$(tree_t) KD3$(tree_t);

/// @brief Build a kd-tree from a given array of points.
///
/// @param points  Pointer to a mutable array of `kd3_point_t`. Content will be reordered.
/// @param npoints Number of points in the array.
/// @param error   Optional output pointer, receives 0 on success or >0 on error.
/// 
/// @return kd3_tree_t* A non-NULL handle on success, NULL on failure.
KD3$(tree_t) *KD3$(tree_create)(KD3$(point_t) *points,
                                size_t npoints,
                                KD3$(error_t) *error);

/// @brief Destroy a tree created with `kd3_tree_create`.
/// 
/// @param tree Pointer to the tree handle to destroy.
void KD3$(tree_destroy)(KD3$(tree_t) *tree);

/// @brief Find the single nearest neighbor (1-NN) for a given target.
///
/// @param tree   The tree handle.
/// @param target Array with query coordinates.
/// @param out    Pointer to a result struct that will be filled with the best match.
/// 
/// @return kd3_error_t
KD3$(error_t) KD3$(tree_query_1nn)(const KD3$(tree_t) *tree,
                                   const KD3$(scalar_t) target[KD3_DIMENSIONS],
                                   KD3$(knn_result_t) *out);

/// @brief Find the distance squared to the nearest neighbor (1-NN) of a given target.
///
/// @param tree   The tree handle.
/// @param target Array with query coordinates.
/// @param out    Pointer to a variable where to store the result.
/// 
/// @return kd3_error_t
KD3$(error_t) KD3$(tree_query_distance2)(const KD3$(tree_t) *tree,
                                         const KD3$(scalar_t) target[KD3_DIMENSIONS],
                                         KD3$(distance_t) *out);

/// @brief Find the k-nearest neighbors (k-NN) for a given target.
///
/// @param tree    The tree handle.
/// @param target  Array with query coordinates.
/// @param results Caller-allocated linear array of at least `k` elements to store results.
/// @param k       Number of neighbours to return (k > 0), later overridden with their actual number.
/// 
/// @return kd3_error_t
KD3$(error_t) KD3$(tree_query_knn)(const KD3$(tree_t) *tree,
                                   const KD3$(scalar_t) target[KD3_DIMENSIONS],
                                   KD3$(knn_result_t) *results,
                                   size_t *k);

/// @brief Find the closest intersection between a ray and points in the Kd-Tree.
///
/// @param tree   The tree handle.
/// @param ro     Ray origin coordinates.
/// @param rd     Ray direction coordinates (unit length for distance semantics).
/// @param max_t  The maximum traversal distance along the ray.
/// @param radius Optional. Represents the mathematical thickness of the ray, in
///               world units.
/// @param out    Pointer to a result struct that will be filled with the best match.
///
/// @note `t` and `max_t` are Euclidean distances only when `rd` is unit length;
/// otherwise they are ray-parameter values.
/// 
/// @return kd3_error_t
KD3$(error_t) KD3$(tree_query_ray)(const KD3$(tree_t) *tree,
                                   const KD3$(scalar_t) ro[KD3_DIMENSIONS],
                                   const KD3$(scalar_t) rd[KD3_DIMENSIONS],
                                   KD3$(scalar_t) max_t,
                                   KD3$(scalar_t) radius,
                                   KD3$(ray_hit_t) *out);

/// @brief Find the distance to the closest intersection between a ray and points in the Kd-Tree (ignores index).
/// @param tree   The tree handle.
/// @param ro     Ray origin coordinates.
/// @param rd     Ray direction coordinates (unit length for distance semantics).
/// @param max_t  The maximum traversal distance along the ray.
/// @param radius Optional. Represents the mathematical thickness of the ray, in
///               world units.
/// @param out    Pointer to a variable where to store the resulting distance.
///
/// @note The returned distance and `max_t` are Euclidean only when `rd` is unit
/// length; otherwise they are ray-parameter values.
/// 
/// @return kd3_error_t
KD3$(error_t) KD3$(tree_query_ray_distance)(const KD3$(tree_t) *tree,
                                            const KD3$(scalar_t) ro[KD3_DIMENSIONS],
                                            const KD3$(scalar_t) rd[KD3_DIMENSIONS],
                                            KD3$(scalar_t) max_t,
                                            KD3$(scalar_t) radius,
                                            KD3$(distance_t) *out);

/// @brief Find the nearest point whose axis-aligned box intersects the ray.
///
/// Each point is treated as a cube of half-size `half_extent`. Unlike
/// kd3_tree_query_ray, the returned `t` is the box *entry* parameter, which is
/// earlier than the closest approach. This is the primitive implemented by the
/// GPU voxel/splat path; prefer kd3_tree_query_ray unless splat semantics are
/// what you want.
///
/// @param tree        The tree handle.
/// @param ro          Ray origin coordinates.
/// @param rd          Ray direction coordinates.
/// @param max_t       The maximum traversal distance along the ray.
/// @param half_extent Half-size of the box around each point, in world units.
/// @param out         Pointer to a result struct that will be filled with the best match.
///
/// @return kd3_error_t
KD3$(error_t) KD3$(tree_query_splat)(const KD3$(tree_t) *tree,
                                     const KD3$(scalar_t) ro[KD3_DIMENSIONS],
                                     const KD3$(scalar_t) rd[KD3_DIMENSIONS],
                                     KD3$(scalar_t) max_t,
                                     KD3$(scalar_t) half_extent,
                                     KD3$(ray_hit_t) *out);

/// @brief Return a default glsl_config_t populated from the
/// compile-time KD3_* macros (D, leaf_size, has_payload, etc.).
KD3$(glsl_config_t) KD3$(glsl_default_config)(void);

/// @brief Generate a GLSL shader string for the given configuration.
///
/// @param config Pointer to a populated glsl_config_t.
/// @return Heap-allocated null-terminated string (must be freed with kd3_free_string).
char *KD3$(glsl_generate_string)(const KD3$(glsl_config_t) *config);


/// @brief Free a string returned by kd3_glsl_generate_string.
/// @param str Pointer returned by kd3_glsl_generate_string. 
void KD3$(free_string)(char *str);


#ifdef __cplusplus
}
#endif

#ifdef KD3_CXX_IMPL
#include <kd3/kd3.hpp>
#include <kd3/glsl.hpp>
#include <cstdlib>
#include <cstring>
#include <memory>

constexpr kd3::cfg_t cfg{
    .max_stack_depth = KD3_MAX_STACK_DEPTH,
    .thres_thread = KD3_THRES_THREAD,
    .leaf_size = KD3_LEAF_SIZE,
    .has_payload = kd3::cfg_t::has_payload_t::KD3_HAS_PAYLOAD,
    .has_aabb = KD3_HAS_AABB != 0
};

using Tree = kd3::KdTree<kd3::limits<KD3_BASE_TYPE, KD3_DIMENSIONS, KD3_DISTANCE_TYPE, KD3_PAYLOAD_TYPE>, cfg>;

// The C ABI views point/knn arrays as the corresponding C++ structs.
static_assert(sizeof(KD3$(point_t)) == sizeof(Tree::FatPoint),
              "kd3 C API: point_t must match FatPoint layout");
static_assert(alignof(KD3$(point_t)) == alignof(Tree::FatPoint),
              "kd3 C API: point_t must match FatPoint alignment");
static_assert(offsetof(KD3$(point_t), payload_id) == offsetof(Tree::FatPoint, payload_id),
              "kd3 C API: point_t payload offset must match FatPoint");
static_assert(sizeof(KD3$(knn_result_t)) == sizeof(Tree::KnnResult),
              "kd3 C API: knn_result_t must match KnnResult layout");
static_assert(alignof(KD3$(knn_result_t)) == alignof(Tree::KnnResult),
              "kd3 C API: knn_result_t must match KnnResult alignment");
static_assert(offsetof(KD3$(knn_result_t), payload_id) == offsetof(Tree::KnnResult, payload_id),
              "kd3 C API: knn_result_t payload offset must match KnnResult");

namespace {
    /**
     * @brief Helper to hold the C++ object while exposing a C‑compatible opaque pointer
     * 
     */
    struct TreeHandle {
        std::unique_ptr<Tree> tree;
    };
}

KD3$(tree_t) *KD3$(tree_create)(KD3$(point_t) *points,
                                size_t npoints,
                                KD3$(error_t) *error)
{
    if (!points || npoints == 0) {
        if (error) *error = KD3$(EmptyInput);
        return nullptr;
    }

    std::span<Tree::FatPoint> span(reinterpret_cast<Tree::FatPoint*>(points), npoints);
    auto maybe = Tree::build(span);
    if (!maybe) {
        if (error) *error = (KD3$(error_t))maybe.error();
        return nullptr;
    }

    auto *handle = new TreeHandle;
    handle->tree = std::make_unique<Tree>(std::move(*maybe));
    if (error) *error = KD3$(Ok);
    return reinterpret_cast<KD3$(tree_t)*>(handle);
}

void KD3$(tree_destroy)(KD3$(tree_t) *tree)
{
    delete reinterpret_cast<TreeHandle*>(tree);
}

KD3$(error_t) KD3$(tree_query_ray)(const KD3$(tree_t) *tree,
                                   const KD3$(scalar_t) ro[KD3_DIMENSIONS],
                                   const KD3$(scalar_t) rd[KD3_DIMENSIONS],
                                   KD3$(scalar_t) max_t,
                                   KD3$(scalar_t) radius,
                                   KD3$(ray_hit_t) *out)
{
    if (!tree || !out) return KD3$(EmptyInput);

    const auto *handle = reinterpret_cast<const TreeHandle*>(tree);
    Tree::point_t p_ro, p_rd;
    for(size_t i=0; i<KD3_DIMENSIONS; ++i) { p_ro[i] = ro[i]; p_rd[i] = rd[i]; }

    auto opt = handle->tree->query_ray(p_ro, p_rd, max_t, radius);
    if (!opt) return (KD3$(error_t))opt.error();

    out->t = opt->t;
    out->payload_id = opt->payload_id;
    return KD3$(Ok);
}

KD3$(error_t) KD3$(tree_query_ray_distance)(const KD3$(tree_t) *tree,
                                            const KD3$(scalar_t) ro[KD3_DIMENSIONS],
                                            const KD3$(scalar_t) rd[KD3_DIMENSIONS],
                                            KD3$(scalar_t) max_t,
                                            KD3$(scalar_t) radius,
                                            KD3$(distance_t) *out)
{
    if (!tree || !out) return KD3$(EmptyInput);

    const auto *handle = reinterpret_cast<const TreeHandle*>(tree);
    Tree::point_t p_ro, p_rd;
    for(size_t i=0; i<KD3_DIMENSIONS; ++i) { p_ro[i] = ro[i]; p_rd[i] = rd[i]; }

    auto opt = handle->tree->query_ray_distance(p_ro, p_rd, max_t, radius);
    if (!opt) return (KD3$(error_t))opt.error();

    *out = *opt;
    return KD3$(Ok);
}

KD3$(error_t) KD3$(tree_query_splat)(const KD3$(tree_t) *tree,
                                     const KD3$(scalar_t) ro[KD3_DIMENSIONS],
                                     const KD3$(scalar_t) rd[KD3_DIMENSIONS],
                                     KD3$(scalar_t) max_t,
                                     KD3$(scalar_t) half_extent,
                                     KD3$(ray_hit_t) *out)
{
    if (!tree || !out) return KD3$(EmptyInput);

    const auto *handle = reinterpret_cast<const TreeHandle*>(tree);
    Tree::point_t p_ro, p_rd;
    for(size_t i=0; i<KD3_DIMENSIONS; ++i) { p_ro[i] = ro[i]; p_rd[i] = rd[i]; }

    auto opt = handle->tree->query_splat(p_ro, p_rd, max_t, half_extent);
    if (!opt) return (KD3$(error_t))opt.error();

    out->t = opt->t;
    out->payload_id = opt->payload_id;
    return KD3$(Ok);
}

KD3$(error_t) KD3$(tree_query_1nn)(const KD3$(tree_t) *tree,
                                   const KD3$(scalar_t) target[KD3_DIMENSIONS],
                                   KD3$(knn_result_t) *out)
{
    if (!tree || !out) return KD3$(EmptyInput);

    const auto *handle = reinterpret_cast<const TreeHandle*>(tree);
    Tree::point_t pt;
    for(size_t i=0; i<KD3_DIMENSIONS; ++i) pt[i] = target[i];

    auto opt = handle->tree->query_1nn(pt);
    if (!opt) return (KD3$(error_t))opt.error();

    out->dist_sq = opt->dist_sq;
    out->payload_id = opt->payload_id;
    return KD3$(Ok);
}

KD3$(error_t) KD3$(tree_query_distance2)(const KD3$(tree_t) *tree,
                                         const KD3$(scalar_t) target[KD3_DIMENSIONS],
                                         KD3$(distance_t) *out)
{
    if (!tree || !out) return KD3$(EmptyInput);

    const auto *handle = reinterpret_cast<const TreeHandle*>(tree);
    Tree::point_t pt;
    for(size_t i=0; i<KD3_DIMENSIONS; ++i) pt[i] = target[i];

    auto opt = handle->tree->query_distance2(pt);
    if (!opt) return (KD3$(error_t))opt.error();

    *out = *opt;
    return KD3$(Ok);
}

KD3$(error_t) KD3$(tree_query_knn)(const KD3$(tree_t) *tree,
                                   const KD3$(scalar_t) target[KD3_DIMENSIONS],
                                   KD3$(knn_result_t) *results,
                                   size_t* k)
{
    if (!tree || k == nullptr || !results) { 
        if (k) *k = 0; 
        return KD3$(EmptyInput);
    }

    const auto *handle = reinterpret_cast<const TreeHandle*>(tree);
    Tree::point_t pt;
    for(size_t i=0; i<KD3_DIMENSIONS; ++i) pt[i] = target[i];

    // KnnResult has identical memory layout to kd3_knn_result_t.
    auto ret = handle->tree->query_knn(pt, {reinterpret_cast<Tree::KnnResult*>(results), *k});
    if(!ret.has_value()){
        *k = 0;
        return (KD3$(error_t))ret.error();
    }
    *k = ret.value().size();
    return KD3$(Ok);
}

KD3$(glsl_config_t) KD3$(glsl_default_config)(void) {
    KD3$(glsl_config_t) cfg;
    cfg.prefix           = "kd3";
    cfg.binding_vals     = 0;
    cfg.binding_dims     = 1;
    cfg.binding_bks      = 2;
    cfg.binding_boxes    = 3;
    cfg.max_k            = 8;
    cfg.D                = KD3_DIMENSIONS;
    cfg.leaf_size        = KD3_LEAF_SIZE;
    cfg.has_payload      = static_cast<int32_t>(kd3::cfg_t::has_payload_t::KD3_HAS_PAYLOAD);
    cfg.has_aabb         = KD3_HAS_AABB != 0 ? 1 : 0;
    cfg.max_stack_depth  = KD3_MAX_STACK_DEPTH;
    cfg.simd_parallelism = kd3::cfg_t::simd_parallelism;
    cfg.bucket_align_words      = 0;
    cfg.split_dims_as_u32_pairs = 0;
    cfg.ray_eps                 = static_cast<float>(kd3::limits<KD3_BASE_TYPE, KD3_DIMENSIONS>::EPS);
    return cfg;
}

char *KD3$(glsl_generate_string)(const KD3$(glsl_config_t) *config) {
    if (!config) return nullptr;

    kd3::GlslConfigDyn dyn;
    dyn.prefix           = config->prefix ? config->prefix : "kd3";
    dyn.binding_vals     = config->binding_vals;
    dyn.binding_dims     = config->binding_dims;
    dyn.binding_bks      = config->binding_bks;
    dyn.binding_boxes    = config->binding_boxes;
    dyn.max_k            = config->max_k;
    dyn.D                = config->D;
    dyn.leaf_size        = config->leaf_size;
    dyn.has_payload      = static_cast<kd3::cfg_t::has_payload_t>(config->has_payload);
    dyn.has_aabb         = config->has_aabb != 0;
    dyn.max_stack_depth  = config->max_stack_depth;
    dyn.simd_parallelism = config->simd_parallelism;
    dyn.bucket_align_words      = config->bucket_align_words;
    dyn.split_dims_as_u32_pairs = config->split_dims_as_u32_pairs != 0;
    dyn.ray_eps                 = config->ray_eps;

    std::string result = kd3::generate_glsl_dyn(dyn);
    char *buf = static_cast<char*>(std::malloc(result.size() + 1));
    if (!buf) return nullptr;
    std::memcpy(buf, result.data(), result.size());
    buf[result.size()] = '\0';
    return buf;
}

void KD3$(free_string)(char *str) {
    std::free(str);
}

#undef KD3_CXX_IMPL

#endif

#undef KD3_NS
#undef KD3$_1
#undef KD3$_2
#undef KD3$
#undef KD3_SIMD_PARALLELISM
#undef KD3_BASE_TYPE
#undef KD3_DISTANCE_TYPE
#undef KD3_PAYLOAD_TYPE
#undef KD3_LEAF_SIZE
#undef KD3_HAS_PAYLOAD
#undef KD3_HAS_AABB
#undef KD3_THRES_THREAD
#undef KD3_MAX_STACK_DEPTH
#undef KD3_DIMENSIONS
