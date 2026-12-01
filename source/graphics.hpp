#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "graphics_internal.hpp"

namespace graphics {

struct GpuBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr;
	VkDeviceSize size = 0;
};

struct ShadowMap {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	std::vector<VkImageView> layerViews;
};

VkFormat selectShadowDepthFormat(VkExtent2D extent, uint32_t& maxLayers);
bool createShadowMap(VkFormat format, VkExtent2D extent, VkImageViewType viewType,
					 uint32_t layers, ShadowMap& map);
void destroyShadowMap(ShadowMap& map);
VkSampler createShadowSampler();

bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, GpuBuffer& result);
bool createDeviceLocalBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
							 GpuBuffer& result);
void destroyBuffer(GpuBuffer& buffer);
bool uploadBuffer(const GpuBuffer& buffer, const void* data, size_t size);
bool immediateSubmit(const std::function<void(VkCommandBuffer)>& record);

std::vector<uint32_t> readShader(const std::string& filename);
VkShaderModule createShaderModule(const std::vector<uint32_t>& words);

} // namespace graphics
