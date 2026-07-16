/* Standalone test: matmul_q8_0 compute dispatch */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define VK_CHECK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { \
    fprintf(stderr, "FAIL: %d at %s:%d\n", r, __FILE__, __LINE__); exit(1); }} while(0)

int main() {
    setvbuf(stdout, NULL, _IONBF, 0);
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app };
    VkInstance inst;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t n; vkEnumeratePhysicalDevices(inst, &n, NULL);
    VkPhysicalDevice phys; vkEnumeratePhysicalDevices(inst, &n, &phys);
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);
    printf("Device: %s\n", props.deviceName);

    uint32_t qf = ~0u, qc;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, NULL);
    VkQueueFamilyProperties *qps = malloc(qc * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qc, qps);
    for (uint32_t i = 0; i < qc; i++)
        if (qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    free(qps);
    if (qf == ~0u) { fprintf(stderr, "No compute queue\n"); return 1; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    VkDevice dev;
    VK_CHECK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qf, 0, &queue);

    /* Load matmul_q8_0.spv */
    FILE *f = fopen("vulkan/shaders/spv/matmul_q8_0.spv", "rb");
    if (!f) { fprintf(stderr, "matmul_q8_0.spv not found\n"); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(sz);
    fread(code, 1, sz, f); fclose(f);

    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sz, .pCode = code };
    VkShaderModule mod;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &mod));
    free(code);

    /* Pipeline: 3 storage buffers (x, w, out) */
    VkDescriptorSetLayoutBinding bindings[3] = {};
    for (int i = 0; i < 3; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3, .pBindings = bindings };
    VkDescriptorSetLayout dsl;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkPushConstantRange pr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 20 };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr };
    VkPipelineLayout pl;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    VkComputePipelineCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod; cpci.stage.pName = "main";
    cpci.layout = pl;
    VkPipeline pipeline;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipeline));

    /* Buffers: same layout as DS4 (host-visible, coherent) */
    const uint32_t in_dim = 4096, out_dim = 4096, blocks = (in_dim + 31) / 32;
    const uint32_t n_tok = 1, y_scale = out_dim;
    
    VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    
    /* Input: n_tok * in_dim floats */
    bci.size = (VkDeviceSize)n_tok * in_dim * sizeof(float);
    VkBuffer xbuf; VkDeviceMemory xmem;
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &xbuf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, xbuf, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t mt = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1 << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { mt = i; break; }
    VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size, .memoryTypeIndex = mt };
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &xmem));
    VK_CHECK(vkBindBufferMemory(dev, xbuf, xmem, 0));
    float *xdata; vkMapMemory(dev, xmem, 0, VK_WHOLE_SIZE, 0, (void**)&xdata);
    for (uint32_t i = 0; i < in_dim; i++) xdata[i] = 1.0f;

    /* Weight: out_dim * blocks * 36 bytes (Q8_0 format) */
    bci.size = (VkDeviceSize)out_dim * blocks * 36;
    VkBuffer wbuf; VkDeviceMemory wmem;
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &wbuf));
    vkGetBufferMemoryRequirements(dev, wbuf, &mr); mt = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1 << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { mt = i; break; }
    mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &wmem));
    VK_CHECK(vkBindBufferMemory(dev, wbuf, wmem, 0));
    uint8_t *wdata; vkMapMemory(dev, wmem, 0, VK_WHOLE_SIZE, 0, (void**)&wdata);
    /* Simple Q8_0: d=1.0/128, all qs=1 => dot = in_dim * d */
    for (uint32_t r = 0; r < out_dim; r++) {
        uint8_t *row = wdata + (VkDeviceSize)r * blocks * 36;
        for (uint32_t b = 0; b < blocks; b++) {
            *(uint16_t*)(row + b * 36) = 0x3c00; /* f16: 1.0 */
            memset(row + b * 36 + 2, 1, 32);
            /* Pad: 2 bytes of zeros for alignment */
            row[b * 36 + 34] = 0; row[b * 36 + 35] = 0;
        }
    }

    /* Output: n_tok * out_dim floats */
    bci.size = (VkDeviceSize)n_tok * out_dim * sizeof(float);
    VkBuffer obuf; VkDeviceMemory omem;
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &obuf));
    vkGetBufferMemoryRequirements(dev, obuf, &mr); mt = ~0u;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((mr.memoryTypeBits & (1 << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { mt = i; break; }
    mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &omem));
    VK_CHECK(vkBindBufferMemory(dev, obuf, omem, 0));

    /* Descriptor pool + set */
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &dps };
    VkDescriptorPool dp;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
    VkDescriptorSetAllocateInfo dsai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl };
    VkDescriptorSet ds;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

    VkDescriptorBufferInfo bufs[3] = {
        {xbuf, 0, VK_WHOLE_SIZE},
        {wbuf, 0, VK_WHOLE_SIZE},
        {obuf, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet w[3];
    for (int i = 0; i < 3; i++) {
        memset(&w[i], 0, sizeof(w[i]));
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = ds; w[i].dstBinding = i; w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w[i].pBufferInfo = &bufs[i];
    }
    vkUpdateDescriptorSets(dev, 3, w, 0, NULL);

    /* Command pool + buffer */
    VkCommandPoolCreateInfo cpci2 = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = qf, .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT };
    VkCommandPool pool;
    VK_CHECK(vkCreateCommandPool(dev, &cpci2, NULL, &pool));
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence;
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));

    printf("Testing matmul_q8_0: in_dim=%u out_dim=%u blocks=%u\n", in_dim, out_dim, blocks);
    
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    struct { uint32_t in_dim, out_dim, n_tok, blocks, y_scale; } pc = {
        in_dim, out_dim, n_tok, blocks, y_scale
    };
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cb, y_scale, 1, n_tok);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &cb };
    printf("Submitting...\n");
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));

    printf("Polling...\n");
    int ok = 0;
    for (int i = 0; i < 500000; i++) {
        VkResult r = vkGetFenceStatus(dev, fence);
        if (r == VK_SUCCESS) { ok = 1; break; }
        if (r != VK_NOT_READY) { printf("Fence error: %d\n", r); break; }
    }
    if (ok) {
        printf("OK! data[0]=%f data[512]=%f data[4095]=%f\n", xdata[0], xdata[512], xdata[4095]);
    } else {
        printf("FAIL - GPU hangs on matmul_q8_0 dispatch!\n");
    }

    vkDestroyFence(dev, fence, NULL);
    vkFreeCommandBuffers(dev, pool, 1, &cb);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipeline, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyShaderModule(dev, mod, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkFreeMemory(dev, xmem, NULL); vkDestroyBuffer(dev, xbuf, NULL);
    vkFreeMemory(dev, wmem, NULL); vkDestroyBuffer(dev, wbuf, NULL);
    vkFreeMemory(dev, omem, NULL); vkDestroyBuffer(dev, obuf, NULL);
    vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
    return ok ? 0 : 1;
}
