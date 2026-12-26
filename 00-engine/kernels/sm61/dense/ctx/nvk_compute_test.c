// Minimal NVK compute probe — decisive test: does NVK dispatch compute on the
// P40 (GPU0, nouveau-bound) without hanging/faulting like the raw-ioctl m1 probe?
//
// Build:  gcc -Wall -Wextra -O2 -o nvk_compute_test nvk_compute_test.c -lvulkan
// Run:    VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nouveau_icd.json \
//         ./nvk_compute_test nvk_compute.spv
//
// Exit 0 = compute ran and readback == 0xDEADBEEF (NVK compute WORKS).
// Hang / GPU fifo fault in dmesg = NVK dispatch broken on this GPU too.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(const char *what, VkResult r) {
    fprintf(stderr, "FAIL: %s -> VkResult %d\n", what, (int)r);
    return 1;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 2) { fprintf(stderr, "usage: %s <shader.spv>\n", argv[0]); return 2; }

    // Read SPIR-V
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen spv"); return 2; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz % 4) { fprintf(stderr, "bad spv size %ld\n", sz); return 2; }
    unsigned *spv = malloc((size_t)sz);
    if (fread(spv, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);
    printf("[nvk] spv %ld bytes, magic=0x%08x\n", sz, spv[0]);

    // Instance
    VkApplicationInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ici = {0};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ici, NULL, &inst);
    if (r) return fail("vkCreateInstance", r);

    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(inst, &ndev, NULL);
    if (!ndev) { fprintf(stderr, "no physical devices (is nouveau bound to GPU0?)\n"); return 1; }
    VkPhysicalDevice pdevs[8]; if (ndev > 8) ndev = 8;
    vkEnumeratePhysicalDevices(inst, &ndev, pdevs);
    printf("[nvk] %u physical device(s)\n", ndev);

    VkPhysicalDevice pd = pdevs[0];
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    printf("[nvk] device[0] = %s (vendor 0x%04x, driverVer 0x%09x)\n",
           props.deviceName, props.vendorID, props.driverVersion);

    // Compute queue family
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL);
    VkQueueFamilyProperties qfam[8]; if (nq > 8) nq = 8;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qfam);
    int qidx = -1;
    for (uint32_t i = 0; i < nq; i++)
        if (qfam[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qidx = (int)i; break; }
    if (qidx < 0) { fprintf(stderr, "no compute queue family\n"); return 1; }
    printf("[nvk] compute queue family = %d\n", qidx);

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {0};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = (uint32_t)qidx;
    qci.queueCount = 1; qci.pQueuePriorities = &qprio;
    VkDeviceCreateInfo dci = {0};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    r = vkCreateDevice(pd, &dci, NULL, &dev);
    if (r) return fail("vkCreateDevice", r);
    printf("[nvk] device created\n");
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, (uint32_t)qidx, 0, &queue);
    printf("[nvk] queue gotten\n");

    // Storage buffer (host visible + coherent)
    VkBufferCreateInfo bci = {0};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 64; bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuffer buf = VK_NULL_HANDLE;
    r = vkCreateBuffer(dev, &bci, NULL, &buf); if (r) return fail("vkCreateBuffer", r);
    printf("[nvk] buffer created\n");
    VkMemoryRequirements memreq; vkGetBufferMemoryRequirements(dev, buf, &memreq);
    VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkPhysicalDeviceMemoryProperties memprops;
    vkGetPhysicalDeviceMemoryProperties(pd, &memprops);
    int mti = -1;
    for (uint32_t i = 0; i < memprops.memoryTypeCount; i++)
        if ((memprops.memoryTypes[i].propertyFlags & need) == need) { mti = (int)i; break; }
    if (mti < 0) { fprintf(stderr, "no host-visible coherent memory type\n"); return 1; }
    VkMemoryAllocateInfo mai = {0};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = memreq.size; mai.memoryTypeIndex = (uint32_t)mti;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    r = vkAllocateMemory(dev, &mai, NULL, &mem); if (r) return fail("vkAllocateMemory", r);
    vkBindBufferMemory(dev, buf, mem, 0);
    printf("[nvk] memory allocated+bound\n");

    // Descriptor set layout (storage buffer, compute stage)
    VkDescriptorSetLayoutBinding dl = {0};
    dl.binding = 0; dl.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dl.descriptorCount = 1; dl.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dslci = {0};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1; dslci.pBindings = &dl;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    r = vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl); if (r) return fail("vkCreateDescriptorSetLayout", r);
    VkPipelineLayoutCreateInfo plci = {0};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    r = vkCreatePipelineLayout(dev, &plci, NULL, &pl); if (r) return fail("vkCreatePipelineLayout", r);

    // Shader module + compute pipeline
    VkShaderModuleCreateInfo smci = {0};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = (size_t)sz; smci.pCode = spv;
    VkShaderModule smod = VK_NULL_HANDLE;
    r = vkCreateShaderModule(dev, &smci, NULL, &smod);
    if (r) return fail("vkCreateShaderModule (SPIR-V invalid?)", r);
    VkPipelineShaderStageCreateInfo psci = {0};
    psci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    psci.stage = VK_SHADER_STAGE_COMPUTE_BIT; psci.module = smod; psci.pName = "main";
    VkComputePipelineCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage = psci; cpci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
    if (r) return fail("vkCreateComputePipelines", r);
    vkDestroyShaderModule(dev, smod, NULL);
    printf("[nvk] pipeline created\n");

    // Descriptor set
    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = VK_NULL_HANDLE; // need a pool
    // create a descriptor pool
    VkDescriptorPoolSize dps = {0};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; dps.descriptorCount = 1;
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &dps;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    r = vkCreateDescriptorPool(dev, &dpci, NULL, &dp); if (r) return fail("vkCreateDescriptorPool", r);
    dsai.descriptorPool = dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    r = vkAllocateDescriptorSets(dev, &dsai, &ds); if (r) return fail("vkAllocateDescriptorSets", r);
    printf("[nvk] descriptor set allocated\n");
    VkDescriptorBufferInfo dbi = {0};
    dbi.buffer = buf; dbi.offset = 0; dbi.range = 4;
    VkWriteDescriptorSet wds = {0};
    wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds.dstSet = ds; wds.dstBinding = 0; wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wds.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(dev, 1, &wds, 0, NULL);
    printf("[nvk] descriptor updated\n");

    // Command buffer: dispatch
    VkCommandPoolCreateInfo cpci2 = {0};
    cpci2.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci2.queueFamilyIndex = (uint32_t)qidx;
    VkCommandPool cpool = VK_NULL_HANDLE;
    r = vkCreateCommandPool(dev, &cpci2, NULL, &cpool); if (r) return fail("vkCreateCommandPool", r);
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cpool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    r = vkAllocateCommandBuffers(dev, &cbai, &cb); if (r) return fail("vkAllocateCommandBuffers", r);
    VkCommandBufferBeginInfo cbti = {0};
    cbti.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    r = vkBeginCommandBuffer(cb, &cbti); if (r) return fail("vkBeginCommandBuffer", r);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    printf("[nvk] command buffer recorded\n");
    printf("[nvk] dispatching...\n"); fflush(stdout);
    vkCmdDispatch(cb, 1, 1, 1);
    r = vkEndCommandBuffer(cb); if (r) return fail("vkEndCommandBuffer", r);

    VkSubmitInfo si = {0};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    r = vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE); if (r) return fail("vkQueueSubmit", r);
    r = vkQueueWaitIdle(queue);
    if (r) return fail("vkQueueWaitIdle (GPU faulted?)", r);
    printf("[nvk] queue idle — dispatch completed\n");

    // Readback
    void *mapped = NULL;
    r = vkMapMemory(dev, mem, 0, 4, 0, &mapped); if (r) return fail("vkMapMemory", r);
    unsigned val = *(unsigned *)mapped;
    vkUnmapMemory(dev, mem);
    printf("[nvk] readback = 0x%08x (expect 0xdeadbeef)\n", val);

    int ok = (val == 0xDEADBEEFu);
    printf("[nvk] %s\n", ok ? "PASS — NVK compute WORKS on this GPU"
                             : "FAIL — readback mismatch");
    free(spv);
    return ok ? 0 : 1;
}
