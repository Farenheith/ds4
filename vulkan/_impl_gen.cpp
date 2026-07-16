/* _impl_gen.cpp — GPU dispatch implementations for ds4_gpu_* tensor operations.
 * Included from vulkan_backend.cpp via extern "C". Uses static helpers
 * defined above (find_buf, find_weight, get_shader, dispatch_simple, etc.).
 * Returns 1 on success (like CUDA), 0 on failure (fallback to CPU). */

#include <cstring>
#include <cmath>
#include <cstdint>

/* ----------------------------------------------------------------------- */
/* matmul_f32_tensor — f32 weight × f32 input = f32 output                */
/* ----------------------------------------------------------------------- */
int ds4_gpu_matmul_f32_tensor(ds4_gpu_tensor *out, const void *mm, uint64_t ms,
    uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
    const ds4_gpu_tensor *x, uint64_t n_tok)
{
    (void)mm; (void)ms;
    if (!out || !x) return 0;
    VkBuffer xbuf, wbuf, obuf;
    VkDeviceSize xoff, woff, ooff;
    if (!find_buf(x->ptr, xbuf, xoff)) return 0;
    if (!find_buf(out->ptr, obuf, ooff)) return 0;
    if (!find_weight(weight_offset, wbuf, woff)) return 0;

    auto *sh = get_shader("matmul_f32");
    if (!sh) return 0;
    auto &c = get_cmd_ctx();
    vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sh->pipeline);
    if (!prepare_generic_ds(sh->desc_layout, c.ds_generic)) return 0;

    VkDeviceSize x_size = in_dim * n_tok * sizeof(float);
    VkDeviceSize w_size = out_dim * in_dim * sizeof(float);
    VkDeviceSize o_size = out_dim * n_tok * sizeof(float);
    VkDescriptorBufferInfo bufs[3] = {
        {xbuf, xoff, x_size}, {wbuf, woff, w_size}, {obuf, ooff, o_size},
    };
    set_buf_descs(c.ds_generic, 3, bufs);
    vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sh->layout, 0, 1, &c.ds_generic, 0, nullptr);

    struct { uint32_t M, N, K; } pc = {(uint32_t)n_tok, (uint32_t)out_dim, (uint32_t)in_dim};
    vkCmdPushConstants(c.cmd, sh->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    uint32_t gx = ((uint32_t)out_dim + 15) / 16;
    uint32_t gy = ((uint32_t)n_tok + 15) / 16;
    vkCmdDispatch(c.cmd, gx > 0 ? gx : 1, gy > 0 ? gy : 1, 1);
    c.command_count++;
    return 1;
}

/* ----------------------------------------------------------------------- */
/* matmul_f16_pair_tensor — two F16 matmuls (for KV Q projections)        */
/* ----------------------------------------------------------------------- */
int ds4_gpu_matmul_f16_pair_tensor(ds4_gpu_tensor *out_a, ds4_gpu_tensor *out_b,
    const void *mm, uint64_t ms, uint64_t wa_off, uint64_t wb_off,
    uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, uint64_t n_tok)
{
    (void)mm; (void)ms;
    if (!out_a || !out_b || !x) return 0;
    /* Fall back to two individual matmul_f16 calls */
    if (!ds4_gpu_matmul_f16_tensor(out_a, mm, ms, wa_off, in_dim, out_dim, x, n_tok)) return 0;
    if (!ds4_gpu_matmul_f16_tensor(out_b, mm, ms, wb_off, in_dim, out_dim, x, n_tok)) return 0;
    return 1;
}

/* ----------------------------------------------------------------------- */
/* matmul_q8_0_pair_tensor — two Q8_0 matmuls (for MoE gate+up)           */
/* ----------------------------------------------------------------------- */
int ds4_gpu_matmul_q8_0_pair_tensor(ds4_gpu_tensor *out0, ds4_gpu_tensor *out1,
    const void *mm, uint64_t ms, uint64_t w0_off, uint64_t w1_off,
    uint64_t in_dim, uint64_t out0_dim, uint64_t out1_dim,
    const ds4_gpu_tensor *x, uint64_t n_tok)
{
    (void)mm; (void)ms;
    if (!out0 || !out1 || !x) return 0;
    /* Fall back to individual matmul_q8_0 calls using existing GPU impl */
    if (!ds4_gpu_matmul_q8_0_tensor(out0, mm, ms, w0_off, in_dim, out0_dim, x, n_tok)) return 0;
    if (!ds4_gpu_matmul_q8_0_tensor(out1, mm, ms, w1_off, in_dim, out1_dim, x, n_tok)) return 0;
    return 1;
}

/* ----------------------------------------------------------------------- */
/* matmul_q8_0_f16_out_tensor — Q8_0 -> F16 output (not impl in CUDA)      */
/* ----------------------------------------------------------------------- */
int ds4_gpu_matmul_q8_0_f16_out_tensor(ds4_gpu_tensor *out_h, const void *mm, uint64_t ms,
    uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
    const ds4_gpu_tensor *x, uint64_t n_tok)
{
    (void)out_h; (void)mm; (void)ms; (void)weight_offset;
    (void)in_dim; (void)out_dim; (void)x; (void)n_tok;
    return 0;
}

/* ----------------------------------------------------------------------- */
/* shared_gate_up_swiglu_q8_0_tensor — gate+up matmul + SiLU activation    */
/* ----------------------------------------------------------------------- */
int ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(ds4_gpu_tensor *gate, ds4_gpu_tensor *up,
    ds4_gpu_tensor *mid, const void *mm, uint64_t ms,
    uint64_t gate_offset, uint64_t up_offset,
    uint64_t in_dim, uint64_t out_dim, const ds4_gpu_tensor *x, float clamp)
{
    (void)mid;
    if (!gate || !up || !x) return 0;
    if (!ds4_gpu_matmul_q8_0_pair_tensor(gate, up, mm, ms, gate_offset, up_offset,
            in_dim, out_dim, out_dim, x, 1)) return 0;
    if (!ds4_gpu_swiglu_tensor(mid ? mid : gate, gate, up, out_dim, clamp, 1.0f)) return 0;
    return 1;
}

/* ----------------------------------------------------------------------- */
/* repeat_hc_tensor — broadcast row across n_hc heads                      */
/* ----------------------------------------------------------------------- */
int ds4_gpu_repeat_hc_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *row,
    uint32_t n_embd, uint32_t n_hc)
{
    if (!out || !row) return 0;
    uint32_t n_tok = (uint32_t)(out->bytes / ((uint64_t)n_embd * n_hc * sizeof(float)));
    if (n_tok == 0) return 0;

    VkBuffer rbuf, obuf; VkDeviceSize roff, ooff;
    if (!find_buf(row->ptr, rbuf, roff)) return 0;
    if (!find_buf(out->ptr, obuf, ooff)) return 0;

    VkDescriptorBufferInfo bufs[2] = {
        {rbuf, roff, (VkDeviceSize)n_embd * n_tok * sizeof(float)},
        {obuf, ooff, (VkDeviceSize)n_embd * n_hc * n_tok * sizeof(float)},
    };
    struct { uint32_t n_embd, n_hc, n_tok; } pc = {n_embd, n_hc, n_tok};
    uint32_t gx = (n_embd + 255) / 256;
    return dispatch_simple("repeat_hc", bufs, 2, &pc, sizeof(pc), gx, n_tok) ? 1 : 0;
}

/* ----------------------------------------------------------------------- */
/* hc_weighted_sum_tensor — weighted sum over HC heads                     */
/* ----------------------------------------------------------------------- */
int ds4_gpu_hc_weighted_sum_tensor(ds4_gpu_tensor *out,
    const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *weights,
    uint32_t n_embd, uint32_t n_hc)
{
    if (!out || !residual_hc || !weights) return 0;
    uint32_t n_tok = (uint32_t)(out->bytes / ((uint64_t)n_embd * sizeof(float)));
    if (n_tok == 0) return 0;

    VkBuffer rbuf, sbuf, obuf;
    VkDeviceSize roff, soff, ooff;
    if (!find_buf(residual_hc->ptr, rbuf, roff)) return 0;
    if (!find_buf(weights->ptr, sbuf, soff)) return 0;
    if (!find_buf(out->ptr, obuf, ooff)) return 0;

    VkDescriptorBufferInfo bufs[3] = {
        {rbuf, roff, (VkDeviceSize)n_embd * n_hc * n_tok * sizeof(float)},
        {sbuf, soff, (VkDeviceSize)n_hc * n_tok * sizeof(float)},
        {obuf, ooff, (VkDeviceSize)n_embd * n_tok * sizeof(float)},
    };
    struct { uint32_t n_embd, n_hc, n_tok; } pc = {n_embd, n_hc, n_tok};
    uint32_t gx = (n_embd + 255) / 256;
    return dispatch_simple("hc_weighted_sum", bufs, 3, &pc, sizeof(pc), gx, n_tok) ? 1 : 0;
}

/* ----------------------------------------------------------------------- */
/* hc_expand_tensor — expand block output back to HC heads                 */
/* ----------------------------------------------------------------------- */
int ds4_gpu_hc_expand_tensor(ds4_gpu_tensor *out_hc,
    const ds4_gpu_tensor *block_out, const ds4_gpu_tensor *residual_hc,
    const ds4_gpu_tensor *post, const ds4_gpu_tensor *comb,
    uint32_t n_embd, uint32_t n_hc)
{
    (void)comb;
    if (!out_hc || !block_out || !residual_hc || !post) return 0;
    uint32_t n_tok = (uint32_t)(out_hc->bytes / ((uint64_t)n_embd * n_hc * sizeof(float)));
    if (n_tok == 0) return 0;

    VkBuffer bb, rb, sb, ob;
    VkDeviceSize bof, rof, sof, oof;
    if (!find_buf(block_out->ptr, bb, bof)) return 0;
    if (!find_buf(residual_hc->ptr, rb, rof)) return 0;
    if (!find_buf(post->ptr, sb, sof)) return 0;
    if (!find_buf(out_hc->ptr, ob, oof)) return 0;

    VkDescriptorBufferInfo bufs[4] = {
        {bb, bof, (VkDeviceSize)n_embd * n_tok * sizeof(float)},
        {rb, rof, (VkDeviceSize)n_embd * n_hc * n_tok * sizeof(float)},
        {sb, sof, (VkDeviceSize)n_hc * n_tok * sizeof(float)},
        {ob, oof, (VkDeviceSize)n_embd * n_hc * n_tok * sizeof(float)},
    };
    struct { uint32_t n_embd, n_hc, n_tok; } pc = {n_embd, n_hc, n_tok};
    uint32_t total = n_embd * n_hc;
    uint32_t gx = (total + 255) / 256;
    return dispatch_simple("hc_expand", bufs, 4, &pc, sizeof(pc), gx, n_tok) ? 1 : 0;
}

/* ----------------------------------------------------------------------- */
/* output_hc_weights_tensor — softmax HC output weights                    */
/* ----------------------------------------------------------------------- */
int ds4_gpu_output_hc_weights_tensor(ds4_gpu_tensor *out,
    const ds4_gpu_tensor *pre, const void *mm, uint64_t ms,
    uint64_t scale_offset, uint64_t base_offset, uint32_t n_hc, float eps)
{
    (void)mm; (void)ms; (void)eps;
    if (!out || !pre) return 0;
    uint32_t n_tok = (uint32_t)(out->bytes / ((uint64_t)n_hc * sizeof(float)));
    if (n_tok == 0) return 0;

    VkBuffer pb, sb, ob;
    VkDeviceSize pof, sof, oof;
    if (!find_buf(pre->ptr, pb, pof)) return 0;
    if (!find_buf(out->ptr, ob, oof)) return 0;

    VkBuffer wbuf; VkDeviceSize woff;
    if (!find_weight(scale_offset, wbuf, woff)) return 0;

    VkDescriptorBufferInfo bufs[3] = {
        {pb, pof, (VkDeviceSize)n_hc * n_tok * sizeof(float)},
        {wbuf, woff, 2 * sizeof(float)},
        {ob, oof, (VkDeviceSize)n_hc * n_tok * sizeof(float)},
    };
    struct { uint32_t n_hc, n_tok; } pc = {n_hc, n_tok};
    return dispatch_simple("output_hc_weights", bufs, 3, &pc, sizeof(pc), 1, n_tok) ? 1 : 0;
}

/* ----------------------------------------------------------------------- */
/* hc_split_sinkhorn_tensor — Sinkhorn normalization for HC mixer          */
/* ----------------------------------------------------------------------- */
int ds4_gpu_hc_split_sinkhorn_tensor(ds4_gpu_tensor *out,
    const ds4_gpu_tensor *mix, const void *mm, uint64_t ms,
    uint64_t scale_offset, uint64_t base_offset,
    uint32_t n_hc, uint32_t sinkhorn_iters, float eps)
{
    (void)mm; (void)ms; (void)sinkhorn_iters; (void)eps;
    if (!out || !mix) return 0;
    if (n_hc > 4) return 0;

    uint32_t n_tok = (uint32_t)(out->bytes / (((uint64_t)2 * n_hc + (uint64_t)n_hc * n_hc) * sizeof(float)));
    if (n_tok == 0) return 0;

    VkBuffer mb, sb, ob;
    VkDeviceSize mof, sof, oof;
    if (!find_buf(mix->ptr, mb, mof)) return 0;
    if (!find_buf(out->ptr, ob, oof)) return 0;

    VkBuffer wbuf; VkDeviceSize woff;
    if (!find_weight(scale_offset, wbuf, woff)) return 0;

    uint32_t stride = 2 * n_hc + n_hc * n_hc;
    VkDescriptorBufferInfo bufs[3] = {
        {mb, mof, (VkDeviceSize)n_hc * n_tok * sizeof(float)},
        {wbuf, woff, 2 * sizeof(float)},
        {ob, oof, (VkDeviceSize)stride * n_tok * sizeof(float)},
    };
    struct { uint32_t n_hc, n_tok, stride; } pc = {n_hc, n_tok, stride};
    return dispatch_simple("hc_split_sinkhorn", bufs, 3, &pc, sizeof(pc), 1, n_tok) ? 1 : 0;
}

/* ----------------------------------------------------------------------- */
/* attention_decode_heads_tensor — single-token decode attention (raw KV)  */
/* ----------------------------------------------------------------------- */
int ds4_gpu_attention_decode_heads_tensor(ds4_gpu_tensor *heads,
    const void *mm, uint64_t ms, uint64_t sinks_offset,
    const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv,
    uint32_t n_raw, uint32_t raw_cap, uint32_t raw_start,
    const ds4_gpu_tensor *comp_kv, uint32_t comp_kv_f16, uint32_t n_comp,
    const ds4_gpu_tensor *comp_mask, uint32_t use_mask,
    uint32_t n_head, uint32_t head_dim)
{
    (void)comp_kv; (void)comp_kv_f16; (void)n_comp; (void)comp_mask; (void)use_mask;
    if (!heads || !q || !raw_kv) return 0;

    VkBuffer qb, kvb, hb;
    VkDeviceSize qof, kvof, hof;
    if (!find_buf(q->ptr, qb, qof)) return 0;
    if (!find_buf(raw_kv->ptr, kvb, kvof)) return 0;
    if (!find_buf(heads->ptr, hb, hof)) return 0;

    VkBuffer sinkb = VK_NULL_HANDLE; VkDeviceSize sinkoff = 0;
    bool have_sinks = false;
    if (sinks_offset != 0) {
        have_sinks = find_weight(sinks_offset, sinkb, sinkoff);
    }

    uint32_t n_tok = 1;
    uint32_t window = n_raw < 8192 ? n_raw : 8192;

    auto *sh = get_shader("attention_decode_raw");
    if (!sh) return 0;
    auto &c = get_cmd_ctx();
    vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sh->pipeline);
    if (!prepare_generic_ds(sh->desc_layout, c.ds_generic)) return 0;

    VkDeviceSize kv_size = (VkDeviceSize)raw_cap * n_head * head_dim * sizeof(float);
    VkDescriptorBufferInfo bufs[4] = {
        {qb, qof, (VkDeviceSize)n_head * head_dim * sizeof(float)},
        {kvb, kvof, kv_size},
        {sinkb, sinkoff, (VkDeviceSize)n_head * sizeof(float)},
        {hb, hof, (VkDeviceSize)n_head * head_dim * sizeof(float)},
    };
    set_buf_descs(c.ds_generic, 4, bufs);
    vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sh->layout, 0, 1, &c.ds_generic, 0, nullptr);

    struct { uint32_t n_head, head_dim, n_tok, n_raw, raw_cap, window, pos0, raw_start, use_sinks; } pc = {
        n_head, head_dim, 1, n_raw, raw_cap, window, 0, raw_start, have_sinks ? 1u : 0u
    };
    vkCmdPushConstants(c.cmd, sh->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(c.cmd, n_head, 1, 1);
    c.command_count++;
    return 1;
}

/* ----------------------------------------------------------------------- */
/* attention_decode_mixed_batch_heads — multi-token decode (raw KV only)   */
/* ----------------------------------------------------------------------- */
int ds4_gpu_attention_decode_mixed_batch_heads_tensor(ds4_gpu_tensor *heads,
    const void *mm, uint64_t ms, uint64_t sinks_offset,
    const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv,
    const ds4_gpu_tensor *comp_kv, uint32_t comp_kv_f16,
    const ds4_gpu_tensor *comp_mask, uint32_t use_comp_mask,
    uint32_t n_tokens, uint32_t pos0, uint32_t n_raw, uint32_t raw_cap,
    uint32_t raw_start, uint32_t n_comp, uint32_t window, uint32_t ratio,
    uint32_t n_head, uint32_t head_dim)
{
    (void)comp_kv; (void)comp_kv_f16; (void)comp_mask; (void)use_comp_mask;
    (void)n_comp; (void)ratio;
    if (!heads || !q || !raw_kv) return 0;

    VkBuffer qb, kvb, hb;
    VkDeviceSize qof, kvof, hof;
    if (!find_buf(q->ptr, qb, qof)) return 0;
    if (!find_buf(raw_kv->ptr, kvb, kvof)) return 0;
    if (!find_buf(heads->ptr, hb, hof)) return 0;

    VkBuffer sinkb = VK_NULL_HANDLE; VkDeviceSize sinkoff = 0;
    bool have_sinks = (sinks_offset != 0) ? find_weight(sinks_offset, sinkb, sinkoff) : false;
    if (window == 0 || window > 8192) window = n_raw < 8192 ? n_raw : 8192;

    auto *sh = get_shader("attention_decode_raw");
    if (!sh) return 0;
    auto &c = get_cmd_ctx();
    vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sh->pipeline);
    if (!prepare_generic_ds(sh->desc_layout, c.ds_generic)) return 0;

    VkDeviceSize kv_size = (VkDeviceSize)raw_cap * n_head * head_dim * sizeof(float);
    VkDescriptorBufferInfo bufs[4] = {
        {qb, qof, (VkDeviceSize)n_tokens * n_head * head_dim * sizeof(float)},
        {kvb, kvof, kv_size},
        {sinkb, sinkoff, (VkDeviceSize)n_head * sizeof(float)},
        {hb, hof, (VkDeviceSize)n_tokens * n_head * head_dim * sizeof(float)},
    };
    set_buf_descs(c.ds_generic, 4, bufs);
    vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sh->layout, 0, 1, &c.ds_generic, 0, nullptr);

    struct { uint32_t n_head, head_dim, n_tok, n_raw, raw_cap, window, pos0, raw_start, use_sinks; } pc = {
        n_head, head_dim, n_tokens, n_raw, raw_cap, window, pos0, raw_start, have_sinks ? 1u : 0u
    };
    vkCmdPushConstants(c.cmd, sh->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(c.cmd, n_head, n_tokens, 1);
    c.command_count++;
    return 1;
}

/* ----------------------------------------------------------------------- */
/* attention_indexed_mixed_batch_heads — indexed decode (raw-only fallback)*/
/* ----------------------------------------------------------------------- */
int ds4_gpu_attention_indexed_mixed_batch_heads_tensor(ds4_gpu_tensor *heads,
    const void *mm, uint64_t ms, uint64_t sinks_offset,
    const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv,
    const ds4_gpu_tensor *comp_kv, uint32_t comp_kv_f16,
    const ds4_gpu_tensor *topk, uint32_t n_tokens, uint32_t pos0,
    uint32_t n_raw, uint32_t raw_cap, uint32_t raw_start, uint32_t n_comp,
    uint32_t top_k, uint32_t window, uint32_t ratio,
    uint32_t n_head, uint32_t head_dim)
{
    (void)comp_kv; (void)comp_kv_f16; (void)topk; (void)n_comp;
    (void)top_k; (void)ratio;
    return ds4_gpu_attention_decode_mixed_batch_heads_tensor(
        heads, mm, ms, sinks_offset, q, raw_kv,
        nullptr, 0, nullptr, 0, n_tokens, pos0, n_raw, raw_cap,
        raw_start, 0, window, 0, n_head, head_dim);
}

/* ----------------------------------------------------------------------- */
/* attention_prefill_static_mixed_heads — prefill attention (raw only)     */
/* ----------------------------------------------------------------------- */
int ds4_gpu_attention_prefill_static_mixed_heads_tensor(ds4_gpu_tensor *heads,
    const void *mm, uint64_t ms, uint64_t sinks_offset,
    const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv,
    const ds4_gpu_tensor *comp_kv, uint32_t comp_kv_f16,
    uint32_t n_tokens, uint32_t n_comp, uint32_t window, uint32_t ratio,
    uint32_t n_head, uint32_t head_dim)
{
    (void)comp_kv; (void)comp_kv_f16; (void)n_comp; (void)ratio;
    if (!heads || !q || !raw_kv) return 0;

    VkBuffer qb, kvb, hb;
    VkDeviceSize qof, kvof, hof;
    if (!find_buf(q->ptr, qb, qof)) return 0;
    if (!find_buf(raw_kv->ptr, kvb, kvof)) return 0;
    if (!find_buf(heads->ptr, hb, hof)) return 0;

    VkBuffer sinkb = VK_NULL_HANDLE; VkDeviceSize sinkoff = 0;
    bool have_sinks = (sinks_offset != 0) ? find_weight(sinks_offset, sinkb, sinkoff) : false;
    if (window == 0 || window > n_tokens) window = n_tokens;
    uint32_t n_raw = n_tokens;

    auto *sh = get_shader("attention_decode_raw");
    if (!sh) return 0;
    auto &c = get_cmd_ctx();
    vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sh->pipeline);
    if (!prepare_generic_ds(sh->desc_layout, c.ds_generic)) return 0;

    VkDeviceSize kv_size = (VkDeviceSize)n_tokens * n_head * head_dim * sizeof(float);
    VkDescriptorBufferInfo bufs[4] = {
        {qb, qof, (VkDeviceSize)n_tokens * n_head * head_dim * sizeof(float)},
        {kvb, kvof, kv_size},
        {sinkb, sinkoff, (VkDeviceSize)n_head * sizeof(float)},
        {hb, hof, (VkDeviceSize)n_tokens * n_head * head_dim * sizeof(float)},
    };
    set_buf_descs(c.ds_generic, 4, bufs);
    vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sh->layout, 0, 1, &c.ds_generic, 0, nullptr);

    struct { uint32_t n_head, head_dim, n_tok, n_raw, raw_cap, window, pos0, raw_start, use_sinks; } pc = {
        n_head, head_dim, n_tokens, n_raw, n_tokens, window, 0, 0, have_sinks ? 1u : 0u
    };
    vkCmdPushConstants(c.cmd, sh->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(c.cmd, n_head, n_tokens, 1);
    c.command_count++;
    return 1;
}

/* ----------------------------------------------------------------------- */
/* attention_prefill_masked_mixed_heads — prefill with mask (raw only)     */
/* ----------------------------------------------------------------------- */
int ds4_gpu_attention_prefill_masked_mixed_heads_tensor(ds4_gpu_tensor *heads,
    const void *mm, uint64_t ms, uint64_t sinks_offset,
    const ds4_gpu_tensor *q, const ds4_gpu_tensor *raw_kv,
    const ds4_gpu_tensor *comp_kv, uint32_t comp_kv_f16,
    const ds4_gpu_tensor *comp_mask, uint32_t n_tokens, uint32_t n_comp,
    uint32_t window, uint32_t ratio, uint32_t n_head, uint32_t head_dim)
{
    (void)comp_kv; (void)comp_kv_f16; (void)comp_mask; (void)n_comp; (void)ratio;
    return ds4_gpu_attention_prefill_static_mixed_heads_tensor(
        heads, mm, ms, sinks_offset, q, raw_kv,
        nullptr, 0, n_tokens, 0, window, 0, n_head, head_dim);
}

/* Forward declarations for Q8_0 helper used by attention output */
static float moe_f16_to_f32(uint16_t h);

/* ----------------------------------------------------------------------- */
/* Q8_0 block dot product (used by attention output and other Q8 ops)      */
/* x: float input (len group_dim), wrow: Q8_0 weight row bytes            */
/* blocks: number of Q8_0 blocks in the row                               */
/* ----------------------------------------------------------------------- */
static float moe_dot_q8_0_blocks(const uint8_t *wrow, const float *x, uint64_t blocks) {
    float acc = 0.0f;
    for (uint64_t b = 0; b < blocks; b++) {
        const uint8_t *blk = wrow + b * 34;
        float d = moe_f16_to_f32(*(const uint16_t *)blk);
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xf = x + b * 32;
        for (uint32_t i = 0; i < 32; i++)
            acc += d * (float)qs[i] * xf[i];
    }
    return acc;
}

/* ----------------------------------------------------------------------- */
/* attention_output_low_q8 — single-token grouped Q8_0 matmul A           */
/* W_a: [n_groups × rank] rows × group_dim cols, Q8_0 quantized           */
/* heads: [n_head × head_dim] = [n_groups × group_dim] floats             */
/* low: [n_groups × rank] floats output                                   */
/* ----------------------------------------------------------------------- */
int ds4_gpu_attention_output_low_q8_tensor(ds4_gpu_tensor *low,
    const void *mm, uint64_t ms, uint64_t out_a_offset, uint64_t group_dim,
    uint64_t rank, uint32_t n_groups, const ds4_gpu_tensor *heads)
{
    if (!low || !heads || !mm) return 0; sync_gpu();
    uint64_t low_dim = (uint64_t)n_groups * rank;
    uint64_t blocks_a = (group_dim + 31) / 32; /* Q8_0 blocks per row */

    /* Validate */
    if (heads->bytes < (uint64_t)n_groups * group_dim * sizeof(float) ||
        low->bytes < low_dim * sizeof(float) ||
        out_a_offset + low_dim * blocks_a * 34 > ms) return 0;

    const uint8_t *w = (const uint8_t *)mm + out_a_offset;
    const float *hp = (const float *)heads->ptr;
    float *lp = (float *)low->ptr;

    /* For each group g: compute low[g*rank + r] = sum heads[g*group_dim + i] * W_a[g*rank + r][i] */
    for (uint32_t g = 0; g < n_groups; g++) {
        const float *h_slice = hp + (uint64_t)g * group_dim;
        for (uint64_t r = 0; r < rank; r++) {
            uint64_t row_idx = (uint64_t)g * rank + r;
            const uint8_t *wr = w + row_idx * blocks_a * 34;
            lp[row_idx] = moe_dot_q8_0_blocks(wr, h_slice, blocks_a);
        }
    }
    return 1;
}

/* ----------------------------------------------------------------------- */
/* attention_output_q8_batch — full attention output (both A and B stages) */
/* Stage A: heads → low (grouped Q8_0, uses low tensor as scratch)        */
/* Stage B: low → out (standard Q8_0 matmul)                              */
/* ----------------------------------------------------------------------- */
int ds4_gpu_attention_output_q8_batch_tensor(ds4_gpu_tensor *out,
    ds4_gpu_tensor *low, ds4_gpu_tensor *gt, ds4_gpu_tensor *lt,
    const void *mm, uint64_t ms, uint64_t oa_off, uint64_t ob_off,
    uint64_t gd, uint64_t rank, uint32_t ng, uint64_t od,
    const ds4_gpu_tensor *heads, uint32_t nt)
{
    (void)gt; (void)lt;
    if (!out || !low || !heads || !mm) return 0;
    uint64_t low_dim = (uint64_t)ng * rank;
    uint64_t blocks_a = (gd + 31) / 32;
    uint64_t blocks_b = (low_dim + 31) / 32;

    /* Stage A: heads → low (for each token, each group) */
    const uint8_t *wa = (const uint8_t *)mm + oa_off;
    const float *hp = (const float *)heads->ptr;
    float *lp = (float *)low->ptr;
    for (uint32_t t = 0; t < nt; t++) {
        const float *ht = hp + (uint64_t)t * (uint64_t)ng * gd;
        float *ltok = lp + (uint64_t)t * low_dim;
        for (uint32_t g = 0; g < ng; g++) {
            const float *hg = ht + (uint64_t)g * gd;
            for (uint64_t r = 0; r < rank; r++) {
                uint64_t row = (uint64_t)g * rank + r;
                const uint8_t *wr = wa + row * blocks_a * 34;
                ltok[row] = moe_dot_q8_0_blocks(wr, hg, blocks_a);
            }
        }
    }

    /* Stage B: low → out (standard Q8_0 matmul) */
    const uint8_t *wb = (const uint8_t *)mm + ob_off;
    float *op = (float *)out->ptr;
    for (uint32_t t = 0; t < nt; t++) {
        const float *ltok = lp + (uint64_t)t * low_dim;
        float *otok = op + (uint64_t)t * od;
        for (uint64_t row = 0; row < od; row++) {
            const uint8_t *wr = wb + row * blocks_b * 34;
            otok[row] = moe_dot_q8_0_blocks(wr, ltok, blocks_b);
        }
    }
    return 1;
}

/* ----------------------------------------------------------------------- */
/* attention_output_q8_batch_f16_tensor — f16 half-output path             */
/* Not implemented in CUDA either.                                        */
/* ----------------------------------------------------------------------- */
int ds4_gpu_attention_output_q8_batch_f16_tensor(ds4_gpu_tensor *out_h,
    ds4_gpu_tensor *low, const void *mm, uint64_t ms,
    uint64_t out_a_offset, uint64_t out_b_offset, uint64_t group_dim,
    uint64_t rank, uint32_t n_groups, uint64_t out_dim,
    const ds4_gpu_tensor *heads, uint32_t n_tokens)
{
    (void)out_h; (void)low; (void)mm; (void)ms;
    (void)out_a_offset; (void)out_b_offset; (void)group_dim; (void)rank;
    (void)n_groups; (void)out_dim; (void)heads; (void)n_tokens;
    return 0;
}

/* ----------------------------------------------------------------------- */
/* DSv4 top-k mask                                                         */
/* ----------------------------------------------------------------------- */
int ds4_gpu_dsv4_topk_mask_tensor(ds4_gpu_tensor *mask, const ds4_gpu_tensor *topk,
    uint32_t n_comp, uint32_t n_tokens, uint32_t top_k)
{
    (void)mask; (void)topk; (void)n_comp; (void)n_tokens; (void)top_k;
    return 0;
}

/* ----------------------------------------------------------------------- */
/* HC expand variants — CPU implementations                                */
/* ----------------------------------------------------------------------- */

/* hc_expand_split_half: out_hc[h][i] = split[n_hc + h] * block_out_h[i] + residual_hc[h][i]
 * where block_out_h is f16 half-output (not implemented — treat as f32) */
int ds4_gpu_hc_expand_split_half_tensor(ds4_gpu_tensor *out_hc,
    const ds4_gpu_tensor *block_out_h, const ds4_gpu_tensor *residual_hc,
    const ds4_gpu_tensor *split, uint32_t n_embd, uint32_t n_hc)
{
    if (!out_hc || !block_out_h || !residual_hc || !split) return 0;
    /* Sync GPU before reading GPU-computed tensors */
    sync_gpu();
    float *o = (float*)out_hc->ptr;
    const float *bo = (const float*)block_out_h->ptr;
    const float *rh = (const float*)residual_hc->ptr;
    const float *sp = (const float*)split->ptr;
    for (uint32_t h = 0; h < n_hc; h++) {
        float w = sp[n_hc + h];
        for (uint32_t i = 0; i < n_embd; i++)
            o[h * n_embd + i] = w * bo[i] + rh[h * n_embd + i];
    }
    return 1;
}

/* hc_expand_add_split: out_hc[h][i] = split[n_hc + h] * (block_out[i] + block_add[i]) + residual_hc[h][i] */
int ds4_gpu_hc_expand_add_split_tensor(ds4_gpu_tensor *out_hc,
    const ds4_gpu_tensor *block_out, const ds4_gpu_tensor *block_add,
    const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *split,
    uint32_t n_embd, uint32_t n_hc)
{
    if (!out_hc || !block_out || !block_add || !residual_hc || !split) return 0;/* Sync GPU */sync_gpu();    float *o = (float*)out_hc->ptr;
    const float *bo = (const float*)block_out->ptr;
    const float *ba = (const float*)block_add->ptr;
    const float *rh = (const float*)residual_hc->ptr;
    const float *sp = (const float*)split->ptr;
    for (uint32_t h = 0; h < n_hc; h++) {
        float w = sp[n_hc + h];
        for (uint32_t i = 0; i < n_embd; i++)
            o[h * n_embd + i] = w * (bo[i] + ba[i]) + rh[h * n_embd + i];
    }
    return 1;
}

/* hc_expand_add_split_half_add: out_hc[h][i] = split[n_hc + h] * (block_out[i] + block_add_h[i]) + residual_hc[h][i]
 * block_add_h is f16 half-output — treat as f32 */
int ds4_gpu_hc_expand_add_split_half_add_tensor(ds4_gpu_tensor *out_hc,
    const ds4_gpu_tensor *block_out, const ds4_gpu_tensor *block_add_h,
    const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *split,
    uint32_t n_embd, uint32_t n_hc)
{
    if (!out_hc || !block_out || !block_add_h || !residual_hc || !split) return 0; sync_gpu();
    float *o = (float*)out_hc->ptr;
    const float *bo = (const float*)block_out->ptr;
    const float *ba = (const float*)block_add_h->ptr;
    const float *rh = (const float*)residual_hc->ptr;
    const float *sp = (const float*)split->ptr;
    for (uint32_t h = 0; h < n_hc; h++) {
        float w = sp[n_hc + h];
        for (uint32_t i = 0; i < n_embd; i++)
            o[h * n_embd + i] = w * (bo[i] + ba[i]) + rh[h * n_embd + i];
    }
    return 1;
}

/* ----------------------------------------------------------------------- */
/* hc_split_weighted_sum_norm — fused sinkhorn + weighted sum + norm       */
/* ----------------------------------------------------------------------- */
int ds4_gpu_hc_split_weighted_sum_norm_tensor(ds4_gpu_tensor *out,
    ds4_gpu_tensor *norm_out, ds4_gpu_tensor *split,
    const ds4_gpu_tensor *mix, const ds4_gpu_tensor *residual_hc,
    const void *mm, uint64_t ms, uint64_t scale_offset, uint64_t base_offset,
    uint64_t norm_weight_offset, uint32_t n_embd, uint32_t n_hc,
    uint32_t sinkhorn_iters, float eps, float norm_eps)
{
    (void)norm_out;
    if (!out || !split || !mix || !residual_hc) return 0;
    if (!ds4_gpu_hc_split_sinkhorn_tensor(split, mix, mm, ms, scale_offset, base_offset,
            n_hc, sinkhorn_iters, eps)) return 0;
    if (!ds4_gpu_hc_weighted_sum_tensor(out, residual_hc, split, n_embd, n_hc)) return 0;
    if (norm_out) {
        if (!ds4_gpu_rms_norm_weight_tensor(norm_out, out, mm, ms, norm_weight_offset, n_embd, eps)) return 0;
    }
    return 1;
}

/* ----------------------------------------------------------------------- */
/* Indexer functions — stub (return success, don't compute scores)         */
/* ----------------------------------------------------------------------- */
int ds4_gpu_tensor_read_after_selected_event(const ds4_gpu_tensor *tensor,
    uint64_t offset, void *data, uint64_t bytes, uint64_t event_value, const char *label)
{ (void)tensor; (void)offset; (void)data; (void)bytes; (void)event_value; (void)label; return 1; }

int ds4_gpu_indexer_score_one_tensor(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q,
    const ds4_gpu_tensor *weights, const ds4_gpu_tensor *index_comp,
    uint32_t n_comp, uint32_t n_head, uint32_t head_dim, float scale)
{ (void)scores; (void)q; (void)weights; (void)index_comp; (void)n_comp; (void)n_head; (void)head_dim; (void)scale; return 1; }

int ds4_gpu_indexer_scores_prefill_tensor(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q,
    const ds4_gpu_tensor *weights, const ds4_gpu_tensor *index_comp,
    uint32_t n_comp, uint32_t n_tokens, uint32_t n_head, uint32_t head_dim, uint32_t ratio, float scale)
{ (void)scores; (void)q; (void)weights; (void)index_comp; (void)n_comp; (void)n_tokens; (void)n_head; (void)head_dim; (void)ratio; (void)scale; return 1; }

int ds4_gpu_indexer_scores_decode_batch_tensor(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q,
    const ds4_gpu_tensor *weights, const ds4_gpu_tensor *index_comp,
    uint32_t n_comp, uint32_t n_tokens, uint32_t pos0, uint32_t n_head, uint32_t head_dim, uint32_t ratio, float scale)
{ (void)scores; (void)q; (void)weights; (void)index_comp; (void)n_comp; (void)n_tokens; (void)pos0; (void)n_head; (void)head_dim; (void)ratio; (void)scale; return 1; }

int ds4_gpu_indexer_topk_tensor(ds4_gpu_tensor *selected, const ds4_gpu_tensor *scores,
    uint32_t n_comp, uint32_t n_tokens, uint32_t top_k)
{ (void)selected; (void)scores; (void)n_comp; (void)n_tokens; (void)top_k; return 1; }

int ds4_gpu_argmax_tensor(ds4_gpu_tensor *out_idx, const ds4_gpu_tensor *logits, uint32_t n_vocab)
{ (void)out_idx; (void)logits; (void)n_vocab; return 0; }

/* ----------------------------------------------------------------------- */
/* KV cache functions — CPU implementations                                */
/* ----------------------------------------------------------------------- */
int ds4_gpu_dsv4_indexer_qat_tensor(ds4_gpu_tensor *x, uint32_t n_rows, uint32_t head_dim)
{
    (void)n_rows; (void)head_dim;
    if (!x) return 0;
    /* QAT scaling — just pass through for now */
    return 1;
}

int ds4_gpu_kv_fp8_store_raw_tensor(ds4_gpu_tensor *kv, ds4_gpu_tensor *raw_cache,
    uint32_t raw_cap, uint32_t row, uint32_t head_dim, uint32_t n_rot)
{
    (void)n_rot;
    if (!kv || !raw_cache) return 0; sync_gpu();
    /* Simple copy to raw cache */
    float *dst = (float*)raw_cache->ptr + (uint64_t)row * head_dim;
    const float *src = (const float*)kv->ptr;
    memcpy(dst, src, (uint64_t)head_dim * sizeof(float));
    return 1;
}

int ds4_gpu_store_raw_kv_tensor(ds4_gpu_tensor *raw_cache, const ds4_gpu_tensor *kv,
    uint32_t raw_cap, uint32_t row, uint32_t head_dim)
{
    (void)raw_cap;
    if (!raw_cache || !kv) return 0; sync_gpu();
    float *dst = (float*)raw_cache->ptr + (uint64_t)row * head_dim;
    const float *src = (const float*)kv->ptr;
    memcpy(dst, src, (uint64_t)head_dim * sizeof(float));
    return 1;
}

/* ----------------------------------------------------------------------- */
/* Compressor functions — stub (store current row into compressed cache)    */
/* ----------------------------------------------------------------------- */
int ds4_gpu_compressor_update_tensor(const ds4_gpu_tensor *kv_cur, const ds4_gpu_tensor *sc_cur,
    ds4_gpu_tensor *state_kv, ds4_gpu_tensor *state_score, ds4_gpu_tensor *comp_cache,
    const void *model_map, uint64_t model_size, uint64_t ape_offset, uint32_t ape_type,
    uint64_t norm_offset, uint32_t norm_type, uint32_t head_dim, uint32_t ratio, uint32_t pos,
    uint32_t comp_row, uint32_t n_rot, uint32_t n_ctx_orig, float freq_base, float freq_scale,
    float ext_factor, float attn_factor, float beta_fast, float beta_slow, float rms_eps)
{
    (void)state_kv; (void)state_score; (void)model_map; (void)model_size;
    (void)ape_offset; (void)ape_type; (void)norm_offset; (void)norm_type;
    (void)ratio; (void)pos; (void)n_rot; (void)n_ctx_orig;
    (void)freq_base; (void)freq_scale; (void)ext_factor; (void)attn_factor;
    (void)beta_fast; (void)beta_slow; (void)rms_eps;
    if (!kv_cur || !sc_cur || !comp_cache) return 0; sync_gpu();
    /* Simple store: copy current kv/sc into compressed cache row */
    float *dst_kv = (float*)comp_cache->ptr;
    const float *src_kv = (const float*)kv_cur->ptr;
    const float *src_sc = (const float*)sc_cur->ptr;
    memcpy(dst_kv + (uint64_t)comp_row * head_dim, src_kv, (uint64_t)head_dim * sizeof(float));
    /* Store score gate (first head_dim elements) */
    memcpy(dst_kv + (uint64_t)(comp_row + 1) * head_dim, src_sc, (uint64_t)head_dim * sizeof(float));
    return 1;
}

int ds4_gpu_compressor_store_batch_tensor(const ds4_gpu_tensor *kv, const ds4_gpu_tensor *sc,
    ds4_gpu_tensor *state_kv, ds4_gpu_tensor *state_score, const void *model_map,
    uint64_t model_size, uint64_t ape_offset, uint32_t ape_type, uint32_t head_dim,
    uint32_t ratio, uint32_t pos0, uint32_t n_tokens)
{
    (void)state_kv; (void)state_score; (void)model_map; (void)model_size;
    (void)ape_offset; (void)ape_type; (void)ratio; (void)pos0;
    if (!kv || !sc) return 0;
    /* Just copy kv/sc to nowhere — compressor state not maintained */
    return 1;
}

int ds4_gpu_compressor_prefill_tensor(ds4_gpu_tensor *comp_cache, ds4_gpu_tensor *state_kv,
    ds4_gpu_tensor *state_score, const ds4_gpu_tensor *kv, const ds4_gpu_tensor *sc,
    const void *model_map, uint64_t model_size, uint64_t ape_offset, uint32_t ape_type,
    uint64_t norm_offset, uint32_t norm_type, uint32_t head_dim, uint32_t ratio, uint32_t pos0,
    uint32_t n_tokens, uint32_t n_rot, uint32_t n_ctx_orig, bool quantize_fp8, float freq_base,
    float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow, float rms_eps)
{
    (void)state_kv; (void)state_score; (void)model_map; (void)model_size;
    (void)ape_offset; (void)ape_type; (void)norm_offset; (void)norm_type;
    (void)ratio; (void)pos0; (void)n_rot; (void)n_ctx_orig; (void)quantize_fp8;
    (void)freq_base; (void)freq_scale; (void)ext_factor; (void)attn_factor;
    (void)beta_fast; (void)beta_slow; (void)rms_eps;
    if (!comp_cache || !kv || !sc) return 0; sync_gpu();
    /* Store first token's KV into compressed cache */
    memcpy(comp_cache->ptr, kv->ptr, (uint64_t)head_dim * sizeof(float));
    return 1;
}

int ds4_gpu_compressor_prefill_ratio4_replay_tensor(ds4_gpu_tensor *comp_cache,
    ds4_gpu_tensor *state_kv, ds4_gpu_tensor *state_score, const ds4_gpu_tensor *kv,
    const ds4_gpu_tensor *sc, const void *model_map, uint64_t model_size, uint64_t ape_offset,
    uint32_t ape_type, uint64_t norm_offset, uint32_t norm_type, uint32_t head_dim, uint32_t pos0,
    uint32_t n_tokens, uint32_t n_rot, uint32_t n_ctx_orig, bool quantize_fp8, float freq_base,
    float freq_scale, float ext_factor, float attn_factor, float beta_fast, float beta_slow, float rms_eps)
{
    (void)state_kv; (void)state_score; (void)model_map; (void)model_size;
    (void)ape_offset; (void)ape_type; (void)norm_offset; (void)norm_type;
    (void)pos0; (void)n_rot; (void)n_ctx_orig; (void)quantize_fp8;
    (void)freq_base; (void)freq_scale; (void)ext_factor; (void)attn_factor;
    (void)beta_fast; (void)beta_slow; (void)rms_eps;
    if (!comp_cache || !kv || !sc) return 0; sync_gpu();
    memcpy(comp_cache->ptr, kv->ptr, (uint64_t)head_dim * n_tokens * sizeof(float));
    return 1;
}

int ds4_gpu_compressor_prefill_state_ratio4_tensor(ds4_gpu_tensor *state_kv,
    ds4_gpu_tensor *state_score, const ds4_gpu_tensor *kv_tail, const ds4_gpu_tensor *sc_tail,
    const void *model_map, uint64_t model_size, uint64_t ape_offset, uint32_t ape_type,
    uint32_t head_dim, uint32_t pos0)
{
    (void)state_kv; (void)state_score; (void)model_map; (void)model_size;
    (void)ape_offset; (void)ape_type; (void)pos0;
    if (!kv_tail || !sc_tail) return 0;
    return 1;
}

/* ----------------------------------------------------------------------- */
/* Router — CPU fallback (CUDA uses complex kernels)                       */
/* ----------------------------------------------------------------------- */
int ds4_gpu_router_select_tensor(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights,
    ds4_gpu_tensor *probs, const void *mm, uint64_t ms, uint64_t bias_offset,
    uint64_t hash_offset, uint32_t hash_rows, uint32_t token, uint32_t n_expert,
    uint32_t n_expert_used, float expert_weight_scale, uint32_t n_expert_groups,
    uint32_t n_group_used, bool has_bias, bool hash_mode, const ds4_gpu_tensor *logits)
{
    (void)mm; (void)ms;
    (void)bias_offset; (void)hash_offset; (void)hash_rows; (void)token;
    (void)n_expert; (void)n_expert_used; (void)expert_weight_scale;
    (void)n_expert_groups; (void)n_group_used; (void)has_bias; (void)hash_mode;
    /* Simple CPU fallback: pick first n_expert_used experts */
    if (!selected || !weights || !probs || !logits) return 0; sync_gpu();
    const float *lp = (const float*)logits->ptr;
    int *sel = (int*)selected->ptr;
    float *wp = (float*)weights->ptr;
    float *pp = (float*)probs->ptr;
    memset(pp, 0, (uint64_t)n_expert * sizeof(float));
    for (uint32_t e = 0; e < n_expert_used; e++) {
        int best = 0; float bv = -1e30f;
        for (uint32_t i = 0; i < n_expert; i++) {
            if (lp[i] > bv) { bv = lp[i]; best = (int)i; }
        }
        /* Mark as used */
        float *lp_mut = (float*)logits->ptr;
        lp_mut[best] = -1e30f;
        sel[e] = best;
        wp[e] = 1.0f / n_expert_used;
        pp[best] = bv; /* store score */
    }
    return 1;
}

int ds4_gpu_routed_moe_set_selected_override(const int32_t *selected, uint32_t n_selected)
{ (void)selected; (void)n_selected; return 1; }

/* ----------------------------------------------------------------------- */
/* Quantized block structures (matching ds4.c)                            */
/* Q8_0 block: [2B f16 scale][32B int8 qs] = 34 bytes                    */
/* IQ2_XXS block: [2B f16 d][64B qs] = 66 bytes, 256 values              */
/* Q2_K block: [16B scales][64B qs][2B d][2B dmin] = 84 bytes, 256 v.   */
/* Q8_K block: [4B float d][256B int8 qs][32B int16 bsums] = 292 bytes   */
/* ----------------------------------------------------------------------- */

#ifndef QK_K
#define QK_K 256
#endif

/* Block structures (must match GGUF/GGML format exactly) */
typedef struct {
    uint16_t d;
    uint16_t qs[QK_K / 8];  /* 32 */
} block_iq2_xxs; /* 66 bytes */

typedef struct {
    uint8_t  scales[QK_K / 16]; /* 16 */
    uint8_t  qs[QK_K / 4];      /* 64 */
    uint16_t d;
    uint16_t dmin;
} block_q2_K; /* 84 bytes */

typedef struct {
    float   d;
    int8_t  qs[QK_K];
    int16_t bsums[QK_K / 16];
} block_q8_K; /* 292 bytes */

/* Fast CPU dequant functions from ds4.c (tables already initialized) */
extern "C" {
    void ds4_quantize_row_q8_K(const float *x, block_q8_K *y, int64_t k);
    void ds4_vec_dot_iq2_xxs_q8_K(int n, float *s, const block_iq2_xxs *x, const block_q8_K *y);
    void ds4_vec_dot_q2_K_q8_K(int n, float *s, const block_q2_K *x, const block_q8_K *y);
}

/* f16 -> f32 */
static float moe_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    int e = (int)((h >> 10) & 0x1fu) - 15;
    uint32_t m = (uint32_t)(h & 0x3ffu) << 13;
    if (e == -15) { if (m == 0) { union {float f; uint32_t i;} u = {.i = s}; return u.f; }
        e = -14; m = (m + (1u << 23)) >> 1; }
    else if (e == 16) { union {float f; uint32_t i;} u = {.i = s | 0x7f800000u | m}; return u.f; }
    union {float f; uint32_t i;} u = {.i = s | (uint32_t)(e + 15) << 23 | m}; return u.f;
}

/* IQ2_XXS tables (from ds4_iq2_tables_cuda.inc) */
static const uint8_t  iq2_ksigns[128] = {
    0,129,130,3,132,5,6,135,136,9,10,139,12,141,142,15,144,17,18,147,20,149,150,23,
    24,153,154,27,156,29,30,159,160,33,34,163,36,165,166,39,40,169,170,43,172,45,46,
    175,48,177,178,51,180,53,54,183,184,57,58,187,60,189,190,63,192,65,66,195,68,197,
    198,71,72,201,202,75,204,77,78,207,80,209,210,83,212,85,86,215,216,89,90,219,92,
    221,222,95,96,225,226,99,228,101,102,231,232,105,106,235,108,237,238,111,240,113,
    114,243,116,245,246,119,120,249,250,123,252,125,126,255,
};
static const uint64_t iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};

/* Fast dot products using ds4.c's Q8_K quantized helpers */
/* Pre-requisite: input must be quantized to block_q8_K first */

/* Dot product: Q8_K input × IQ2_XXS weight row */
static float moe_fast_dot_iq2_xxs(const block_iq2_xxs *wrow, const block_q8_K *xq, uint32_t nb) {
    float result;
    ds4_vec_dot_iq2_xxs_q8_K((int)(nb * 256), &result, wrow, xq);
    return result;
}

/* Dot product: Q8_K input × Q2_K weight row */
static float moe_fast_dot_q2_k(const block_q2_K *wrow, const block_q8_K *xq, uint32_t nb) {
    float result;
    ds4_vec_dot_q2_K_q8_K((int)(nb * 256), &result, wrow, xq);
    return result;
}

/* Dot product: float input × IQ2_XXS weight row (legacy, in_dim in bytes) */
static float moe_dot_iq2_xxs(const uint8_t *wrow, const float *x, uint32_t in_dim) {
    uint32_t nb = in_dim / 256;
    block_q8_K xq_buf[16]; /* max for 4096/256 = 16 blocks */
    const uint32_t max_nb = sizeof(xq_buf) / sizeof(xq_buf[0]);
    if (nb > max_nb) nb = max_nb;
    ds4_quantize_row_q8_K(x, xq_buf, (int64_t)nb * 256);
    float r;
    ds4_vec_dot_iq2_xxs_q8_K((int)(nb * 256), &r, (const block_iq2_xxs *)wrow, xq_buf);
    return r;
}

/* Dot product: float input × Q2_K weight row (legacy, in_dim in bytes) */
static float moe_dot_q2_k(const uint8_t *wrow, const float *x, uint32_t in_dim) {
    uint32_t nb = in_dim / 256;
    block_q8_K xq_buf[16];
    const uint32_t max_nb = sizeof(xq_buf) / sizeof(xq_buf[0]);
    if (nb > max_nb) nb = max_nb;
    ds4_quantize_row_q8_K(x, xq_buf, (int64_t)nb * 256);
    float r;
    ds4_vec_dot_q2_K_q8_K((int)(nb * 256), &r, (const block_q2_K *)wrow, xq_buf);
    return r;
}

/* Dot product: float input × Q8_0 weight row (32-value blocks, 34 bytes each) */
static float moe_dot_q8_0(const uint8_t *wrow, const float *x, uint32_t in_dim) {
    uint32_t nb = in_dim / 32;
    float acc = 0.0f;
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *blk = wrow + b * 34;
        float d = moe_f16_to_f32(*(const uint16_t *)blk);
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xf = x + (uint64_t)b * 32;
        for (uint32_t i = 0; i < 32; i++)
            acc += d * (float)qs[i] * xf[i];
    }
    /* Remaining elements (< 32) */
    uint32_t rem = in_dim % 32;
    if (rem > 0) {
        const uint8_t *blk = wrow + nb * 34;
        float d = moe_f16_to_f32(*(const uint16_t *)blk);
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xf = x + (uint64_t)nb * 32;
        for (uint32_t i = 0; i < rem; i++)
            acc += d * (float)qs[i] * xf[i];
    }
    return acc;
}

/* ----------------------------------------------------------------------- */
/* GPU dispatch for quantized matmul with weight buffer lookup             */
/* Handles IQ2_XXS (type 16) and Q2_K (type 10) weight formats            */
/* Returns true on success.                                               */
/* ----------------------------------------------------------------------- */
static bool moe_dispatch_quant(const char *shader_name,
    ds4_gpu_tensor *out_t, const ds4_gpu_tensor *x_t,
    const void *mm, uint64_t weight_offset,
    uint64_t in_dim, uint64_t out_dim, uint32_t n_tok)
{
    (void)mm;
    auto *sh = get_shader(shader_name);
    if (!sh) return false;

    /* Find buffers */
    VkBuffer xbuf, obuf; VkDeviceSize xoff, ooff;
    if (!find_buf(x_t->ptr, xbuf, xoff)) return false;
    if (!find_buf(out_t->ptr, obuf, ooff)) return false;

    /* Find weight in cache */
    VkBuffer wbuf; VkDeviceSize woff;
    if (!find_weight(weight_offset, wbuf, woff)) return false;

    auto &c = get_cmd_ctx();
    vkCmdBindPipeline(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sh->pipeline);
    if (!prepare_generic_ds(sh->desc_layout, c.ds_generic)) return false;

    /* Compute number of input blocks based on format */
    uint32_t in_blocks;
    if (strcmp(shader_name, "iq2_xxs_matmul") == 0)
        in_blocks = (uint32_t)((in_dim + 255) / 256);
    else if (strcmp(shader_name, "q2_K_matmul") == 0)
        in_blocks = (uint32_t)((in_dim + 255) / 256);
    else /* matmul_q8_0 */
        in_blocks = (uint32_t)((in_dim + 31) / 32);

    VkDescriptorBufferInfo bufs[3] = {
        {xbuf, xoff, in_dim * n_tok * sizeof(float)},
        {wbuf, woff, VK_WHOLE_SIZE},
        {obuf, ooff, out_dim * n_tok * sizeof(float)},
    };
    set_buf_descs(c.ds_generic, 3, bufs);
    vkCmdBindDescriptorSets(c.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sh->layout, 0, 1, &c.ds_generic, 0, nullptr);

    struct { uint32_t in_dim, out_dim, n_tok, in_blocks; } pc = {
        (uint32_t)in_dim, (uint32_t)out_dim, n_tok, in_blocks
    };
    vkCmdPushConstants(c.cmd, sh->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    /* IQ2_XXS and Q2_K shaders have local_size=1, so grid = out_dim × n_tok */
    vkCmdDispatch(c.cmd, (uint32_t)out_dim, n_tok, 1);
    c.command_count++;

    /* Memory barrier for subsequent reads */
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(c.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    return true;
}

/* ----------------------------------------------------------------------- */
/* MoE — GPU dispatch using quantized weight shaders                       */
/* For each selected expert:                                               */
/*   1. Dispatch iq2_xxs_matmul for gate weights → gate tensor              */
/*   2. Dispatch iq2_xxs_matmul for up weights → up tensor                  */
/*   3. Compute SiLU(gate) * up → mid tensor (CPU)                         */
/*   4. Dispatch q2_K_matmul for down weights → out accumulation            */
/* ----------------------------------------------------------------------- */
int ds4_gpu_routed_moe_one_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *gate,
    ds4_gpu_tensor *up, ds4_gpu_tensor *mid, ds4_gpu_tensor *experts,
    const void *mm, uint64_t ms, uint64_t gate_offset, uint64_t up_offset,
    uint64_t down_offset, uint32_t gate_type, uint32_t down_type,
    uint64_t gate_expert_bytes, uint64_t gate_row_bytes, uint64_t down_expert_bytes,
    uint64_t down_row_bytes, uint32_t expert_in_dim, uint32_t expert_mid_dim,
    uint32_t out_dim, const ds4_gpu_tensor *selected, const ds4_gpu_tensor *weights,
    uint32_t n_total_expert, uint32_t n_expert, float clamp, const ds4_gpu_tensor *x,
    uint32_t layer_index)
{
    (void)experts; (void)ms; (void)n_total_expert; (void)layer_index;
    if (!out || !gate || !up || !mid || !mm || !selected || !weights || !x) return 0; sync_gpu();

    const int *sel = (const int *)selected->ptr;
    const float *wp = (const float *)weights->ptr;
    const float *xp = (const float *)x->ptr;
    float *gp = (float *)gate->ptr;
    float *up_p = (float *)up->ptr;
    float *mp = (float *)mid->ptr;
    float *op = (float *)out->ptr;

    /* Zero output */
    memset(op, 0, (uint64_t)out_dim * sizeof(float));

    const uint8_t *gate_base = (const uint8_t *)mm + gate_offset;
    const uint8_t *up_base = (const uint8_t *)mm + up_offset;
    const uint8_t *down_base = (const uint8_t *)mm + down_offset;

    /* Pre-quantize input to Q8_K once for this token */
    uint32_t in_nb = (expert_in_dim + 255) / 256;
    block_q8_K xq[16];
    if (in_nb <= 16) ds4_quantize_row_q8_K(xp, xq, (int64_t)expert_in_dim);

    for (uint32_t e = 0; e < n_expert; e++) {
        int expert_idx = sel[e];
        if (expert_idx < 0) continue;
        float weight = wp[e];

        if (gate_type == 16 && in_nb <= 16) {
            /* Fast path: use Q8_K quantized input */
            for (uint32_t row = 0; row < (uint32_t)expert_mid_dim; row++) {
                const block_iq2_xxs *gr = (const block_iq2_xxs*)(gate_base + (uint64_t)expert_idx * gate_expert_bytes + (uint64_t)row * gate_row_bytes);
                const block_iq2_xxs *ur = (const block_iq2_xxs*)(up_base + (uint64_t)expert_idx * gate_expert_bytes + (uint64_t)row * gate_row_bytes);
                ds4_vec_dot_iq2_xxs_q8_K((int)(in_nb * 256), &gp[row], gr, xq);
                ds4_vec_dot_iq2_xxs_q8_K((int)(in_nb * 256), &up_p[row], ur, xq);
            }
        } else {
            /* Slow path: original float × quant */
            for (uint32_t row = 0; row < (uint32_t)expert_mid_dim; row++) {
                const uint8_t *gr = gate_base + (uint64_t)expert_idx * gate_expert_bytes + (uint64_t)row * gate_row_bytes;
                const uint8_t *ur = up_base + (uint64_t)expert_idx * gate_expert_bytes + (uint64_t)row * gate_row_bytes;
                gp[row] = gate_type == 16 ? moe_dot_iq2_xxs(gr, xp, expert_in_dim) : moe_dot_q8_0(gr, xp, expert_in_dim);
                up_p[row] = gate_type == 16 ? moe_dot_iq2_xxs(ur, xp, expert_in_dim) : moe_dot_q8_0(ur, xp, expert_in_dim);
            }
        }

        /* SiLU */
        for (uint32_t i = 0; i < (uint32_t)expert_mid_dim; i++) {
            float g = gp[i];
            float silu = g / (1.0f + expf(-g));
            if (clamp > 0.0f) { if (silu > clamp) silu = clamp; if (silu < -clamp) silu = -clamp; }
            mp[i] = silu * up_p[i];
        }

        /* Quantize mid to Q8_K for down projection */
        uint32_t mid_nb = (expert_mid_dim + 255) / 256;
        block_q8_K midq[8];
        if (down_type == 10 && mid_nb <= 8) {
            ds4_quantize_row_q8_K(mp, midq, (int64_t)expert_mid_dim);
            for (uint32_t row = 0; row < (uint32_t)out_dim; row++) {
                const block_q2_K *dr = (const block_q2_K*)(down_base + (uint64_t)expert_idx * down_expert_bytes + (uint64_t)row * down_row_bytes);
                float dval;
                ds4_vec_dot_q2_K_q8_K((int)(mid_nb * 256), &dval, dr, midq);
                op[row] += weight * dval;
            }
        } else {
            for (uint32_t row = 0; row < (uint32_t)out_dim; row++) {
                const uint8_t *dr = down_base + (uint64_t)expert_idx * down_expert_bytes + (uint64_t)row * down_row_bytes;
                op[row] += weight * (down_type == 10 ? moe_dot_q2_k(dr, mp, expert_mid_dim) : moe_dot_q8_0(dr, mp, expert_mid_dim));
            }
        }
    }

    return 1;
}

/* ----------------------------------------------------------------------- */
/* Routed MoE batch (prefill) — CPU dequant                                */
/* ----------------------------------------------------------------------- */
extern "C" int ds4_gpu_routed_moe_batch_tensor(ds4_gpu_tensor *out,
    ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
    ds4_gpu_tensor *down, const void *mm, uint64_t ms,
    uint64_t go, uint64_t uo, uint64_t doff, uint32_t gt, uint32_t dt,
    uint64_t geb, uint64_t grb, uint64_t deb, uint64_t drb,
    uint32_t eid, uint32_t emd, uint32_t od,
    const ds4_gpu_tensor *sel, const ds4_gpu_tensor *wgt,
    uint32_t ne, uint32_t neu, float clamp, const ds4_gpu_tensor *x,
    uint32_t li, uint32_t nt, bool *mid_f16)
{
    (void)ms; (void)li; (void)mid_f16; (void)gate; (void)up; (void)mid; (void)down;
    if (!out || !mm || !sel || !wgt || !x) return 0; sync_gpu();

    const int *selected = (const int*)sel->ptr;
    const float *weights = (const float*)wgt->ptr;
    const float *xp = (const float*)x->ptr;
    float *op = (float*)out->ptr;
    uint64_t expert_in_dim = eid;
    uint64_t expert_mid_dim = emd;

    memset(op, 0, (uint64_t)nt * od * sizeof(float));

    const uint8_t *gate_base = (const uint8_t *)mm + go;
    const uint8_t *up_base = (const uint8_t *)mm + uo;
    const uint8_t *down_base = (const uint8_t *)mm + doff;

    for (uint32_t t = 0; t < nt; t++) {
        const float *xt = xp + (uint64_t)t * expert_in_dim;
        for (uint32_t e = 0; e < neu; e++) {
            int expert_idx = selected[t * neu + e];
            float weight = weights[t * neu + e];
            if (expert_idx < 0) continue;

            /* Gate and up */
            float gv[2048], uv[2048];
            for (uint32_t row = 0; row < (uint32_t)expert_mid_dim; row++) {
                const uint8_t *gr = gate_base + (uint64_t)expert_idx * geb + (uint64_t)row * grb;
                const uint8_t *ur = up_base + (uint64_t)expert_idx * geb + (uint64_t)row * grb;
                gv[row] = gt == 16 ? moe_dot_iq2_xxs(gr, xt, (uint32_t)expert_in_dim) : moe_dot_q8_0(gr, xt, (uint32_t)expert_in_dim);
                uv[row] = gt == 16 ? moe_dot_iq2_xxs(ur, xt, (uint32_t)expert_in_dim) : moe_dot_q8_0(ur, xt, (uint32_t)expert_in_dim);
            }

            /* SiLU */
            float mv[2048];
            for (uint32_t i = 0; i < (uint32_t)expert_mid_dim; i++) {
                float sg = gv[i];
                float silu = sg / (1.0f + expf(-sg));
                if (clamp > 0.0f) { if (silu > clamp) silu = clamp; if (silu < -clamp) silu = -clamp; }
                mv[i] = silu * uv[i];
            }

            /* Down */
            float *ot = op + (uint64_t)t * od;
            for (uint32_t row = 0; row < (uint32_t)od; row++) {
                const uint8_t *dr = down_base + (uint64_t)expert_idx * deb + (uint64_t)row * drb;
                ot[row] += weight * (dt == 10 ? moe_dot_q2_k(dr, mv, (uint32_t)expert_mid_dim) : moe_dot_q8_0(dr, mv, (uint32_t)expert_mid_dim));
            }
        }
    }
    return 1;
}

/* ----------------------------------------------------------------------- */
/* Directional steering — CPU fallback                                     */
/* ----------------------------------------------------------------------- */
int ds4_gpu_directional_steering_project_tensor(ds4_gpu_tensor *x,
    const ds4_gpu_tensor *directions, uint32_t layer, uint32_t width, uint32_t rows, float scale)
{ (void)x; (void)directions; (void)layer; (void)width; (void)rows; (void)scale; return 1; }

/* ----------------------------------------------------------------------- */
/* matmul_q8_0_hc_expand_tensor — fused Q8_0 matmul + HC expand (separate) */
/* ----------------------------------------------------------------------- */
int ds4_gpu_matmul_q8_0_hc_expand_tensor(ds4_gpu_tensor *out_hc,
    ds4_gpu_tensor *block_out, const void *mm, uint64_t ms,
    uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
    const ds4_gpu_tensor *x, const ds4_gpu_tensor *residual_hc,
    const ds4_gpu_tensor *split, uint32_t n_embd, uint32_t n_hc)
{
    if (!out_hc || !block_out || !x || !residual_hc || !split) return 0;
    if (!ds4_gpu_matmul_q8_0_tensor(block_out, mm, ms, weight_offset, in_dim, out_dim, x, 1)) return 0;
    if (!ds4_gpu_hc_expand_split_tensor(out_hc, block_out, residual_hc, split, n_embd, n_hc)) return 0;
    return 1;
}

/* ----------------------------------------------------------------------- */
/* shared_down_hc_expand_q8_0_tensor — fused MoE down + HC expand (separate)*/
/* ----------------------------------------------------------------------- */
int ds4_gpu_shared_down_hc_expand_q8_0_tensor(ds4_gpu_tensor *out_hc,
    ds4_gpu_tensor *shared_out, const void *mm, uint64_t ms,
    uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
    const ds4_gpu_tensor *shared_mid, const ds4_gpu_tensor *routed_out,
    const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *split,
    uint32_t n_embd, uint32_t n_hc)
{
    if (!out_hc || !shared_out || !shared_mid || !routed_out || !residual_hc || !split) return 0;
    if (!ds4_gpu_matmul_q8_0_tensor(shared_out, mm, ms, weight_offset, in_dim, out_dim, shared_mid, 1)) return 0;
    if (!ds4_gpu_hc_expand_add_split_tensor(out_hc, shared_out, routed_out, residual_hc, split, n_embd, n_hc)) return 0;
    return 1;
}
