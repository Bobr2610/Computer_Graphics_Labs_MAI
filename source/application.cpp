#include "application.hpp"
#include "graphics.hpp"
#include "math.hpp"
#include "octahedron.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <vulkan/vulkan.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace application {
namespace {

using geometry::Vertex;
using graphics::createHostBuffer;
using graphics::destroyBuffer;
using graphics::GpuBuffer;
using graphics::uploadBuffer;
using math::Mat4;
using math::Vec3;

constexpr uint32_t index_count = static_cast<uint32_t>(geometry::octahedronIndices.size());
constexpr uint32_t object_count = 3;
constexpr uint32_t texture_material_count = 3;
constexpr uint32_t main_object_index = 0;
constexpr uint32_t companion_object_index = 1;
constexpr uint32_t floor_object_index = 2;
constexpr float floorHeight = -1.1f;
constexpr std::array<uint16_t, 12> floorIndices{0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7};
constexpr uint32_t floorSideIndexCount = static_cast<uint32_t>(floorIndices.size() / 2);
constexpr uint32_t coneSegments = 32;
constexpr VkExtent2D shadowExtent{2048, 2048};
constexpr size_t sunMapIndex = 0;
constexpr size_t spotMapIndex = 1;
constexpr VkImageLayout shadowReadLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
constexpr VkImageLayout shadowWriteLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
constexpr VkPipelineStageFlags shadowDepthStages =
	VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

enum class ProjectionMode : int {
	perspective = 0,
	orthographic = 1,
};

struct alignas(16) SceneUniform {
	Mat4 view;
	Mat4 projection;
	float cameraPosition[4];
	float ambientColorIntensity[4];
	float directionalDirection[4];
	float directionalColorIntensity[4];
	uint32_t lightCounts[4];
	Mat4 sunViewProjection;
	uint32_t shadowEnabled[4];
};

struct alignas(16) ObjectUniform {
	Mat4 model;
	float albedo[4];
	float material[4];
};

struct alignas(16) PointLightGpu {
	float position[4];
	float colorIntensity[4];
};

struct alignas(16) SpotLightGpu {
	float position[4];
	float direction[4];
	float colorIntensity[4];
	float coneCosines[4];
	Mat4 shadowViewProjection;
};

struct alignas(16) EffectPush {
	float time;
	float strength;
	uint32_t flags;
	float scale;
};

struct TextureImage {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VkSampler sampler = VK_NULL_HANDLE;
	uint32_t width = 0;
	uint32_t height = 0;
};

struct TextureMaterial {
	const char* name = "";
	const char* albedoPath = nullptr;
	const char* specularPath = nullptr;
	const char* emissivePath = nullptr;
	TextureImage albedo;
	TextureImage specular;
	TextureImage emissive;
};

struct MarkerVertex {
	float position[3];
};

static_assert(sizeof(SceneUniform) == 288);
static_assert(sizeof(ObjectUniform) == 96);
static_assert(sizeof(PointLightGpu) == 32);
static_assert(sizeof(SpotLightGpu) == 128);
static_assert(sizeof(EffectPush) == 16);
static_assert(offsetof(SceneUniform, lightCounts) == 192);
static_assert(offsetof(SceneUniform, sunViewProjection) == 208);
static_assert(offsetof(SceneUniform, shadowEnabled) == 272);
static_assert(offsetof(ObjectUniform, material) == 80);

struct PointLight {
	std::array<float, 3> position{1.8f, 1.2f, 2.0f};
	std::array<float, 3> color{1.0f, 0.72f, 0.42f};
	float intensity = 3.0f;
};

struct SpotLight {
	std::array<float, 3> position{-1.8f, 2.2f, 2.6f};
	std::array<float, 3> direction{0.35f, -0.45f, -0.82f};
	std::array<float, 3> color{0.38f, 0.62f, 1.0f};
	float intensity = 7.0f;
	float innerAngleDegrees = 18.0f;
	float outerAngleDegrees = 28.0f;
};

struct Camera {
	ProjectionMode projection = ProjectionMode::perspective;
	std::array<float, 3> position{2.8f, 2.2f, 5.5f};
	float yaw = -27.0f;
	float pitch = -20.0f;
	float fieldOfView = 50.0f;
};

struct Model {
	std::array<float, 3> position{};
	std::array<float, 3> rotation{0.0f, 20.0f, 0.0f};
	std::array<float, 3> scale{0.9f, 0.9f, 0.9f};
	bool showCompanion = true;
	bool showFloor = true;
};

struct Material {
	std::array<float, 3> albedo{1.0f, 1.0f, 1.0f};
	float shininess = 48.0f;
	float specularStrength = 0.7f;
	float emissiveStrength = 1.5f;
	bool animateTexture = true;
};

struct Lighting {
	std::array<float, 3> ambientColor{1.0f, 1.0f, 1.0f};
	float ambientIntensity = 0.08f;
	std::array<float, 3> direction{0.4f, 0.75f, 0.52f};
	std::array<float, 3> color{1.0f, 0.96f, 0.88f};
	float intensity = 0.6f;
	std::vector<PointLight> points{PointLight{}};
	std::vector<SpotLight> spots{SpotLight{}};
	int mode = 0;
	bool enabled = true;
	bool showSources = true;
};

struct Animation {
	double time = 0.0;
	double previousTime = 0.0;
	bool hasPreviousTime = false;
	bool playing = false;
	float radius = 0.6f;
	float height = 0.25f;
	float speed = 1.0f;
};

struct ShadowSettings {
	bool sunEnabled = true;
	bool spotEnabled = true;
	float sunCoverage = 12.0f;
	float depthBias = 1.0f;
};

struct SceneState {
	Camera camera;
	Model model;
	Material material;
	Lighting lighting;
	Animation animation;
	ShadowSettings shadows;
};

enum class LightKind { none, point, spot };
struct LightSelection {
	LightKind kind = LightKind::none;
	size_t index = 0;
};

struct Interaction {
	LightSelection selected;
	bool looking = false;
	double cursorX = 0.0;
	double cursorY = 0.0;
	double previousTime = 0.0;
};

Interaction interaction;
GLFWwindow *inputWindow = nullptr;

SceneState scene;
float sidebarRight = 360.0f;
bool lightsDirty = true;
uint32_t maxPointLights = 0;
uint32_t maxSpotLights = 0;
std::string lightMessage;
std::vector<PointLightGpu> pointData;
std::vector<SpotLightGpu> spotData;

GpuBuffer sceneUniformBuffer;
GpuBuffer vertexBuffer;
GpuBuffer indexBuffer;
GpuBuffer pointLightBuffer;
GpuBuffer spotLightBuffer;
GpuBuffer markerVertexBuffer;
GpuBuffer markerIndexBuffer;
GpuBuffer coneVertexBuffer;
uint32_t markerIndexCount = 0;
uint32_t coneVertexCount = 0;
GpuBuffer modelUniformBuffer;
VkDeviceSize modelUniformStride = 0;
std::vector<ObjectUniform> modelRecords;
std::array<TextureMaterial, texture_material_count> textureMaterials{{
	{"Warm clay", "clay.bmp", "clay_specular.bmp", nullptr},
	{"Night sky", "night.bmp", "night_specular.bmp", "night_emissive.bmp"},
	{"Moss stone", "moss.bmp", nullptr, "moss_emissive.bmp"},
}};
TextureImage blackFallbackTexture;
std::array<VkDescriptorSet, 3> materialDescriptorSets{};
std::array<int, object_count> selectedMaterial{{0, 1, 2}};
double frameTime = 0.0;
bool encodeOutputToSrgb = false;

VkDescriptorSetLayout sceneSetLayout = VK_NULL_HANDLE;
VkDescriptorSetLayout objectSetLayout = VK_NULL_HANDLE;
VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSet sceneDescriptorSet = VK_NULL_HANDLE;
VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
VkPipeline graphicsPipeline = VK_NULL_HANDLE;
VkPipelineLayout markerPipelineLayout = VK_NULL_HANDLE;
VkPipeline markerPipeline = VK_NULL_HANDLE;
VkPipeline conePipeline = VK_NULL_HANDLE;
std::array<graphics::ShadowMap, 2> shadowMaps{};
VkFormat shadowDepthFormat = VK_FORMAT_UNDEFINED;
VkSampler shadowSampler = VK_NULL_HANDLE;
VkPipelineLayout shadowPipelineLayout = VK_NULL_HANDLE;
VkPipeline shadowPipeline = VK_NULL_HANDLE;

uint32_t sceneViewportX(uint32_t framebufferWidth) {
	const float scale = ImGui::GetIO().DisplayFramebufferScale.x;
	return std::min(static_cast<uint32_t>(sidebarRight * scale), framebufferWidth - 1);
}

Vec3 fromArray(const std::array<float, 3> &value) {
	return {value[0], value[1], value[2]};
}

Mat4 directionMatrix(const Vec3 &position, const Vec3 &direction, float radius, float length) {
	const Vec3 forward = math::normalize(direction);
	const Vec3 referenceUp = std::abs(forward.y) > 0.95f ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
	const Vec3 right = math::normalize(math::cross(referenceUp, forward));
	const Vec3 up = math::cross(forward, right);
	Mat4 result{};
	result.at(0, 0) = right.x * radius;
	result.at(1, 0) = right.y * radius;
	result.at(2, 0) = right.z * radius;
	result.at(0, 1) = up.x * radius;
	result.at(1, 1) = up.y * radius;
	result.at(2, 1) = up.z * radius;
	result.at(0, 2) = forward.x * length;
	result.at(1, 2) = forward.y * length;
	result.at(2, 2) = forward.z * length;
	result.at(0, 3) = position.x;
	result.at(1, 3) = position.y;
	result.at(2, 3) = position.z;
	result.at(3, 3) = 1.0f;
	return result;
}

std::vector<MarkerVertex> makeSphereVertices(uint32_t rings, uint32_t sectors,
											 std::vector<uint16_t> &indices) {
	std::vector<MarkerVertex> vertices;
	vertices.reserve((rings + 1) * (sectors + 1));
	for (uint32_t ring = 0; ring <= rings; ++ring) {
		const float v = static_cast<float>(ring) / static_cast<float>(rings);
		const float latitude = math::pi * v;
		for (uint32_t sector = 0; sector <= sectors; ++sector) {
			const float u = static_cast<float>(sector) / static_cast<float>(sectors);
			const float longitude = 2.0f * math::pi * u;
			vertices.push_back({{
				std::sin(latitude) * std::cos(longitude),
				std::cos(latitude),
				std::sin(latitude) * std::sin(longitude),
			}});
		}
	}
	indices.reserve(rings * sectors * 6);
	for (uint32_t ring = 0; ring < rings; ++ring) {
		for (uint32_t sector = 0; sector < sectors; ++sector) {
			const uint16_t a = static_cast<uint16_t>(ring * (sectors + 1) + sector);
			const uint16_t b = static_cast<uint16_t>(a + sectors + 1);
			indices.insert(indices.end(), {a, b, static_cast<uint16_t>(a + 1), static_cast<uint16_t>(a + 1),
										   b, static_cast<uint16_t>(b + 1)});
		}
	}
	return vertices;
}

std::vector<MarkerVertex> makeConeLines() {
	std::vector<MarkerVertex> vertices;
	vertices.reserve(coneSegments * 2 + 10);
	for (uint32_t segment = 0; segment < coneSegments; ++segment) {
		const float angleA = 2.0f * math::pi * static_cast<float>(segment) / coneSegments;
		const float angleB = 2.0f * math::pi * static_cast<float>(segment + 1) / coneSegments;
		const MarkerVertex apex{{0.0f, 0.0f, 0.0f}};
		const MarkerVertex ringA{{std::cos(angleA), std::sin(angleA), 1.0f}};
		const MarkerVertex ringB{{std::cos(angleB), std::sin(angleB), 1.0f}};
		vertices.insert(vertices.end(), {ringA, ringB});
		if (segment % 8 == 0)
			vertices.insert(vertices.end(), {apex, ringA});
	}
	vertices.push_back({{0.0f, 0.0f, 0.0f}});
	vertices.push_back({{0.0f, 0.0f, 1.0f}});
	return vertices;
}

void destroyTexture(TextureImage& texture) {
	auto& context = graphics::internal::context;
	if (texture.sampler != VK_NULL_HANDLE)
		vkDestroySampler(context.device, texture.sampler, nullptr);
	if (texture.view != VK_NULL_HANDLE)
		vkDestroyImageView(context.device, texture.view, nullptr);
	if (texture.image != VK_NULL_HANDLE && context.allocator != VK_NULL_HANDLE)
		vmaDestroyImage(context.allocator, texture.image, texture.allocation);
	texture = {};
}

bool createTexture(const unsigned char* pixels, uint32_t width, uint32_t height, bool srgb,
				   TextureImage& texture, const std::string& label) {
	if (pixels == nullptr || width == 0 || height == 0 ||
		static_cast<uint64_t>(width) * height > std::numeric_limits<size_t>::max() / 4)
		return false;
	auto& context = graphics::internal::context;
	const VkDeviceSize byteCount = static_cast<VkDeviceSize>(width) * height * 4;
	GpuBuffer staging{};
	if (!createHostBuffer(byteCount, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging))
		return false;
	if (!uploadBuffer(staging, pixels, static_cast<size_t>(byteCount))) {
		destroyBuffer(staging);
		return false;
	}
	VkImageCreateInfo imageInfo{};
	imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	imageInfo.imageType = VK_IMAGE_TYPE_2D;
	imageInfo.format = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
	imageInfo.extent = {width, height, 1};
	imageInfo.mipLevels = 1;
	imageInfo.arrayLayers = 1;
	imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
	imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
	imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VmaAllocationCreateInfo allocationInfo{};
	allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if (vmaCreateImage(context.allocator, &imageInfo, &allocationInfo, &texture.image,
				   &texture.allocation, nullptr) != VK_SUCCESS) {
		destroyBuffer(staging);
		std::cerr << "Failed to allocate texture image: " << label << '\n';
		return false;
	}
	texture.width = width;
	texture.height = height;
	const bool uploaded = graphics::immediateSubmit([&](VkCommandBuffer command) {
		VkImageMemoryBarrier barrier{};
		barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
		barrier.srcAccessMask = 0;
		barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.image = texture.image;
		barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
		vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
							 0, 0, nullptr, 0, nullptr, 1, &barrier);
		VkBufferImageCopy copy{};
		copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
		copy.imageExtent = {width, height, 1};
		vkCmdCopyBufferToImage(command, staging.buffer, texture.image,
						   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
		barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
		barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT,
							 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
							 0, 0, nullptr, 0, nullptr, 1, &barrier);
	});
	destroyBuffer(staging);
	if (!uploaded) {
		destroyTexture(texture);
		return false;
	}
	VkImageViewCreateInfo viewInfo{};
	viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	viewInfo.image = texture.image;
	viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
	viewInfo.format = imageInfo.format;
	viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
	if (vkCreateImageView(context.device, &viewInfo, nullptr, &texture.view) != VK_SUCCESS) {
		destroyTexture(texture);
		std::cerr << "Failed to create texture view: " << label << '\n';
		return false;
	}
	VkSamplerCreateInfo samplerInfo{};
	samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
	samplerInfo.magFilter = VK_FILTER_LINEAR;
	samplerInfo.minFilter = VK_FILTER_LINEAR;
	samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
	samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	samplerInfo.maxLod = 0.0f;
	if (vkCreateSampler(context.device, &samplerInfo, nullptr, &texture.sampler) != VK_SUCCESS) {
		destroyTexture(texture);
		std::cerr << "Failed to create texture sampler: " << label << '\n';
		return false;
	}
	return true;
}

bool loadTextureFile(const char* filename, bool srgb, TextureImage& texture) {
	const std::filesystem::path path = std::filesystem::path(OCTAHEDRON_ASSET_DIR) / filename;
	int width = 0;
	int height = 0;
	int sourceChannels = 0;
	unsigned char* pixels = stbi_load(path.string().c_str(), &width, &height, &sourceChannels, 4);
	if (!pixels) {
		std::cerr << "Could not decode texture " << path.string() << ": " << stbi_failure_reason() << '\n';
		return false;
	}
	const bool created = createTexture(pixels, static_cast<uint32_t>(width),
									   static_cast<uint32_t>(height), srgb, texture, path.string());
	stbi_image_free(pixels);
	return created;
}

bool createTextures() {
	const std::array<unsigned char, 4> black{{0, 0, 0, 255}};
	if (!createTexture(black.data(), 1, 1, false, blackFallbackTexture, "black fallback"))
		return false;
	for (TextureMaterial& material : textureMaterials) {
		if (!loadTextureFile(material.albedoPath, true, material.albedo))
			return false;
		if (material.specularPath && !loadTextureFile(material.specularPath, false, material.specular))
			return false;
		if (material.emissivePath && !loadTextureFile(material.emissivePath, true, material.emissive))
			return false;
	}
	return true;
}

bool createMarkerGeometry() {
	std::vector<uint16_t> sphereIndices;
	const std::vector<MarkerVertex> sphereVertices = makeSphereVertices(10, 16, sphereIndices);
	const std::vector<MarkerVertex> coneVertices = makeConeLines();
	markerIndexCount = static_cast<uint32_t>(sphereIndices.size());
	coneVertexCount = static_cast<uint32_t>(coneVertices.size());
	if (!createDeviceLocalBuffer(sphereVertices.data(), sphereVertices.size() * sizeof(MarkerVertex),
								  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, markerVertexBuffer))
		return false;
	if (!createDeviceLocalBuffer(sphereIndices.data(), sphereIndices.size() * sizeof(uint16_t),
								  VK_BUFFER_USAGE_INDEX_BUFFER_BIT, markerIndexBuffer))
		return false;
	return createDeviceLocalBuffer(coneVertices.data(), coneVertices.size() * sizeof(MarkerVertex),
								VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, coneVertexBuffer);
}

bool ensureStorageCapacity(GpuBuffer &buffer, size_t elementCount, size_t elementSize, uint32_t binding) {
	auto &context = graphics::internal::context;
	const VkDeviceSize required = static_cast<VkDeviceSize>(std::max<size_t>(elementCount, 1) * elementSize);
	if (buffer.size >= required)
		return true;
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	if (required > properties.limits.maxStorageBufferRange) {
		std::cerr << "The light array exceeds this device's storage-buffer range\n";
		return false;
	}
	const VkDeviceSize newSize =
		std::min<VkDeviceSize>(std::max(required, std::max<VkDeviceSize>(buffer.size * 2, elementSize)),
							   properties.limits.maxStorageBufferRange);
	GpuBuffer replacement{};
	if (!createHostBuffer(newSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, replacement))
		return false;
	if (sceneDescriptorSet != VK_NULL_HANDLE) {
		const VkDescriptorBufferInfo bufferInfo{replacement.buffer, 0, replacement.size};
		VkWriteDescriptorSet write{};
		write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		write.dstSet = sceneDescriptorSet;
		write.dstBinding = binding;
		write.descriptorCount = 1;
		write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		write.pBufferInfo = &bufferInfo;
		vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
	}
	destroyBuffer(buffer);
	buffer = replacement;
	return true;
}

bool syncLightBuffers() {
	if (!lightsDirty)
		return true;
	pointData.clear();
	pointData.reserve(scene.lighting.points.size());
	for (const PointLight &light : scene.lighting.points) {
		pointData.push_back({
			.position = {light.position[0], light.position[1], light.position[2], 1.0f},
			.colorIntensity = {light.color[0], light.color[1], light.color[2], light.intensity},
		});
	}
	spotData.clear();
	spotData.reserve(scene.lighting.spots.size());
	for (const SpotLight &light : scene.lighting.spots) {
		const Vec3 direction = math::normalize(fromArray(light.direction));
		const float innerCos = std::cos(light.innerAngleDegrees * math::pi / 180.0f);
		const float outerCos = std::cos(light.outerAngleDegrees * math::pi / 180.0f);
		const Mat4 view = math::viewAlong(fromArray(light.position), direction);
		const Mat4 projection = math::perspectiveMatrix(1.0f, 2.0f * light.outerAngleDegrees, 0.1f, 100.0f);
		spotData.push_back({
			.position = {light.position[0], light.position[1], light.position[2], 1.0f},
			.direction = {direction.x, direction.y, direction.z, 0.0f},
			.colorIntensity = {light.color[0], light.color[1], light.color[2], light.intensity},
			.coneCosines = {innerCos, outerCos, 0.0f, 0.0f},
			.shadowViewProjection = math::multiply(projection, view),
		});
	}
	if (!ensureStorageCapacity(pointLightBuffer, pointData.size(), sizeof(PointLightGpu), 1) ||
		!ensureStorageCapacity(spotLightBuffer, spotData.size(), sizeof(SpotLightGpu), 2))
		return false;
	const PointLightGpu emptyPoint{};
	const SpotLightGpu emptySpot{};
	const void *pointSource = pointData.empty() ? static_cast<const void *>(&emptyPoint) : pointData.data();
	const void *spotSource = spotData.empty() ? static_cast<const void *>(&emptySpot) : spotData.data();
	const bool uploaded =
		uploadBuffer(pointLightBuffer, pointSource,
					 pointData.empty() ? sizeof(emptyPoint) : pointData.size() * sizeof(PointLightGpu)) &&
		uploadBuffer(spotLightBuffer, spotSource,
					 spotData.empty() ? sizeof(emptySpot) : spotData.size() * sizeof(SpotLightGpu));
	if (uploaded)
		lightsDirty = false;
	return uploaded;
}

bool ensureModelUniformCapacity(size_t recordCount) {
	const VkDeviceSize required = modelUniformStride * recordCount;
	if (required <= modelUniformBuffer.size)
		return true;
	if (required > std::numeric_limits<uint32_t>::max()) {
		std::cerr << "The dynamic model buffer exceeds Vulkan's dynamic-offset range\n";
		return false;
	}
	const VkDeviceSize capacity = std::max(required, modelUniformBuffer.size * 2);
	GpuBuffer replacement{};
	if (!createHostBuffer(capacity, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, replacement))
		return false;
	destroyBuffer(modelUniformBuffer);
	modelUniformBuffer = replacement;
	if (materialDescriptorSets[0] != VK_NULL_HANDLE) {
		for (VkDescriptorSet set : materialDescriptorSets) {
			VkDescriptorBufferInfo bufferInfo{modelUniformBuffer.buffer, 0, sizeof(ObjectUniform)};
			VkWriteDescriptorSet write{};
			write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			write.dstSet = set;
			write.dstBinding = 0;
			write.descriptorCount = 1;
			write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
			write.pBufferInfo = &bufferInfo;
			vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
		}
	}
	return true;
}

void transitionShadowMaps(VkCommandBuffer commandBuffer, VkImageLayout oldLayout, VkImageLayout newLayout,
						  VkPipelineStageFlags srcStages, VkPipelineStageFlags dstStages,
						  VkAccessFlags srcAccess, VkAccessFlags dstAccess) {
	std::array<VkImageMemoryBarrier, shadowMaps.size()> barriers{};
	for (size_t i = 0; i < barriers.size(); ++i) {
		auto &barrier = barriers[i];
		barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
		barrier.srcAccessMask = srcAccess;
		barrier.dstAccessMask = dstAccess;
		barrier.oldLayout = oldLayout;
		barrier.newLayout = newLayout;
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.image = shadowMaps[i].image;
		barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
	}
	vkCmdPipelineBarrier(commandBuffer, srcStages, dstStages, 0, 0, nullptr, 0, nullptr,
						 static_cast<uint32_t>(barriers.size()), barriers.data());
}

bool ensureSpotShadowLayers(uint32_t count) {
	auto &maps = shadowMaps[spotMapIndex];
	if (count <= maps.layerViews.size())
		return true;
	graphics::ShadowMap replacement{};
	if (!graphics::createShadowMap(shadowDepthFormat, shadowExtent, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
								   count, replacement))
		return false;
	const bool ready = graphics::immediateSubmit([&](VkCommandBuffer commandBuffer) {
		VkImageMemoryBarrier barrier{};
		barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
		barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		barrier.newLayout = shadowReadLayout;
		barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.image = replacement.image;
		barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, count};
		vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
							 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
	});
	if (!ready) {
		graphics::destroyShadowMap(replacement);
		return false;
	}
	const VkDescriptorImageInfo image{shadowSampler, replacement.view, shadowReadLayout};
	VkWriteDescriptorSet write{};
	write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	write.dstSet = sceneDescriptorSet;
	write.dstBinding = 4;
	write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	write.descriptorCount = 1;
	write.pImageInfo = &image;
	vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
	graphics::destroyShadowMap(maps);
	maps = std::move(replacement);
	return true;
}

bool createShadowResources() {
	uint32_t maxLayers = 0;
	shadowDepthFormat = graphics::selectShadowDepthFormat(shadowExtent, maxLayers);
	if (shadowDepthFormat == VK_FORMAT_UNDEFINED) {
		std::cerr << "No supported depth format for 2048 x 2048 comparison-sampled shadow maps\n";
		return false;
	}
	maxSpotLights = std::min(maxSpotLights, maxLayers);
	if (!graphics::createShadowMap(shadowDepthFormat, shadowExtent, VK_IMAGE_VIEW_TYPE_2D,
								   1, shadowMaps[sunMapIndex]) ||
		!graphics::createShadowMap(shadowDepthFormat, shadowExtent, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
								   1, shadowMaps[spotMapIndex]))
		return false;
	shadowSampler = graphics::createShadowSampler();
	if (shadowSampler == VK_NULL_HANDLE) {
		std::cerr << "Failed to create the shadow comparison sampler\n";
		return false;
	}
	return graphics::immediateSubmit([](VkCommandBuffer commandBuffer) {
		transitionShadowMaps(commandBuffer, VK_IMAGE_LAYOUT_UNDEFINED, shadowReadLayout,
							VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
							0, VK_ACCESS_SHADER_READ_BIT);
	});
}

bool createDescriptorLayouts() {
	auto &context = graphics::internal::context;
	std::array<VkDescriptorSetLayoutBinding, 5> sceneBindings{};
	sceneBindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
						VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
	sceneBindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
	sceneBindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
	sceneBindings[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
	sceneBindings[4] = {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
	VkDescriptorSetLayoutCreateInfo sceneLayoutInfo{};
	sceneLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	sceneLayoutInfo.bindingCount = static_cast<uint32_t>(sceneBindings.size());
	sceneLayoutInfo.pBindings = sceneBindings.data();
	if (vkCreateDescriptorSetLayout(context.device, &sceneLayoutInfo, nullptr, &sceneSetLayout) !=
		VK_SUCCESS) {
		std::cerr << "Failed to create the scene descriptor-set layout\n";
		return false;
	}

	const std::array<VkDescriptorSetLayoutBinding, 4> objectBindings{{
		{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
		 VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
	}};
	VkDescriptorSetLayoutCreateInfo objectLayoutInfo{};
	objectLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	objectLayoutInfo.bindingCount = static_cast<uint32_t>(objectBindings.size());
	objectLayoutInfo.pBindings = objectBindings.data();
	if (vkCreateDescriptorSetLayout(context.device, &objectLayoutInfo, nullptr, &objectSetLayout) !=
		VK_SUCCESS) {
		std::cerr << "Failed to create the model descriptor-set layout\n";
		return false;
	}

	const std::array<VkDescriptorPoolSize, 4> poolSizes{{
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, static_cast<uint32_t>(textureMaterials.size())},
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		 static_cast<uint32_t>(textureMaterials.size() * 3 + shadowMaps.size())},
	}};
	VkDescriptorPoolCreateInfo poolInfo{};
	poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	poolInfo.maxSets = 1 + static_cast<uint32_t>(textureMaterials.size());
	poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
	poolInfo.pPoolSizes = poolSizes.data();
	if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
		std::cerr << "Failed to create the application descriptor pool\n";
		return false;
	}

	std::array<VkDescriptorSetLayout, 1 + texture_material_count> layouts{};
	layouts[0] = sceneSetLayout;
	for (size_t i = 0; i < textureMaterials.size(); ++i)
		layouts[1 + i] = objectSetLayout;
	std::array<VkDescriptorSet, 1 + texture_material_count> descriptorSets{};
	VkDescriptorSetAllocateInfo allocateInfo{};
	allocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	allocateInfo.descriptorPool = descriptorPool;
	allocateInfo.descriptorSetCount = static_cast<uint32_t>(layouts.size());
	allocateInfo.pSetLayouts = layouts.data();
	if (vkAllocateDescriptorSets(context.device, &allocateInfo, descriptorSets.data()) != VK_SUCCESS) {
		std::cerr << "Failed to allocate application descriptor sets\n";
		return false;
	}
	sceneDescriptorSet = descriptorSets[0];
	for (size_t i = 0; i < textureMaterials.size(); ++i)
		materialDescriptorSets[i] = descriptorSets[1 + i];

	std::array<VkDescriptorBufferInfo, 3> bufferInfos{};
	bufferInfos[0] = {sceneUniformBuffer.buffer, 0, sizeof(SceneUniform)};
	bufferInfos[1] = {pointLightBuffer.buffer, 0, pointLightBuffer.size};
	bufferInfos[2] = {spotLightBuffer.buffer, 0, spotLightBuffer.size};
	std::array<VkWriteDescriptorSet, 5> writes{};
	for (uint32_t i = 0; i < bufferInfos.size(); ++i) {
		writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[i].dstSet = sceneDescriptorSet;
		writes[i].dstBinding = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType =
			i == 0 ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		writes[i].pBufferInfo = &bufferInfos[i];
	}
	std::array<VkDescriptorImageInfo, shadowMaps.size()> shadowImages{};
	for (uint32_t i = 0; i < shadowImages.size(); ++i) {
		shadowImages[i] = {shadowSampler, shadowMaps[i].view, shadowReadLayout};
		auto &write = writes[3 + i];
		write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		write.dstSet = sceneDescriptorSet;
		write.dstBinding = 3 + i;
		write.descriptorCount = 1;
		write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		write.pImageInfo = &shadowImages[i];
	}
	vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
	for (size_t i = 0; i < textureMaterials.size(); ++i) {
		TextureMaterial& material = textureMaterials[i];
		const TextureImage& specular = material.specular.view ? material.specular : blackFallbackTexture;
		const TextureImage& emissive = material.emissive.view ? material.emissive : blackFallbackTexture;
		const std::array<VkDescriptorImageInfo, 3> images{{
			{material.albedo.sampler, material.albedo.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
			{specular.sampler, specular.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
			{emissive.sampler, emissive.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
		}};
		std::array<VkWriteDescriptorSet, 4> materialWrites{};
		materialWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		materialWrites[0].dstSet = materialDescriptorSets[i];
		materialWrites[0].dstBinding = 0;
		materialWrites[0].descriptorCount = 1;
		materialWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		VkDescriptorBufferInfo objectInfo{modelUniformBuffer.buffer, 0, sizeof(ObjectUniform)};
		materialWrites[0].pBufferInfo = &objectInfo;
		for (uint32_t binding = 1; binding < 4; ++binding) {
			materialWrites[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			materialWrites[binding].dstSet = materialDescriptorSets[i];
			materialWrites[binding].dstBinding = binding;
			materialWrites[binding].descriptorCount = 1;
			materialWrites[binding].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			materialWrites[binding].pImageInfo = &images[binding - 1];
		}
		vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(materialWrites.size()),
							  materialWrites.data(), 0, nullptr);
	}
	return true;
}

bool createPipeline(bool lit, VkPrimitiveTopology topology, VkPipeline &pipeline) {
	auto &context = graphics::internal::context;
	const std::string shaderDir = OCTAHEDRON_SHADER_DIR;
	const auto vertexCode =
		graphics::readShader(shaderDir + (lit ? "/octahedron.vert.spv" : "/marker.vert.spv"));
	const auto fragmentCode =
		graphics::readShader(shaderDir + (lit ? "/octahedron.frag.spv" : "/marker.frag.spv"));
	const VkShaderModule vertexModule = graphics::createShaderModule(vertexCode);
	const VkShaderModule fragmentModule = graphics::createShaderModule(fragmentCode);
	if (vertexModule == VK_NULL_HANDLE || fragmentModule == VK_NULL_HANDLE) {
		if (vertexModule != VK_NULL_HANDLE)
			vkDestroyShaderModule(context.device, vertexModule, nullptr);
		if (fragmentModule != VK_NULL_HANDLE)
			vkDestroyShaderModule(context.device, fragmentModule, nullptr);
		return false;
	}
	const std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
		{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
		 vertexModule, "main", nullptr},
		{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
		 fragmentModule, "main", nullptr},
	}};
	const VkVertexInputBindingDescription vertexBinding{
		0, static_cast<uint32_t>(lit ? sizeof(Vertex) : sizeof(MarkerVertex)), VK_VERTEX_INPUT_RATE_VERTEX};
	const std::array<VkVertexInputAttributeDescription, 3> attributes{{
		{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
		{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
		{2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, texCoord)},
	}};
	VkPipelineVertexInputStateCreateInfo vertexInput{};
	vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertexInput.vertexBindingDescriptionCount = 1;
	vertexInput.pVertexBindingDescriptions = &vertexBinding;
	vertexInput.vertexAttributeDescriptionCount = lit ? static_cast<uint32_t>(attributes.size()) : 1;
	vertexInput.pVertexAttributeDescriptions = attributes.data();
	VkPipelineInputAssemblyStateCreateInfo assembly{};
	assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	assembly.topology = topology;
	VkPipelineViewportStateCreateInfo viewport{};
	viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	viewport.viewportCount = 1;
	viewport.scissorCount = 1;
	VkPipelineRasterizationStateCreateInfo rasterization{};
	rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rasterization.polygonMode = VK_POLYGON_MODE_FILL;
	rasterization.cullMode = lit ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
	rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterization.lineWidth = 1.0f;
	VkPipelineMultisampleStateCreateInfo multisampling{};
	multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	VkPipelineDepthStencilStateCreateInfo depth{};
	depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	depth.depthTestEnable = VK_TRUE;
	depth.depthWriteEnable = topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
	VkPipelineColorBlendAttachmentState blendAttachment{};
	blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
									 VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
	VkPipelineColorBlendStateCreateInfo blend{};
	blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	blend.attachmentCount = 1;
	blend.pAttachments = &blendAttachment;
	const std::array<VkDynamicState, 2> dynamicStates{{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR}};
	VkPipelineDynamicStateCreateInfo dynamic{};
	dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dynamic.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
	dynamic.pDynamicStates = dynamicStates.data();
	VkGraphicsPipelineCreateInfo info{};
	info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	info.stageCount = static_cast<uint32_t>(stages.size());
	info.pStages = stages.data();
	info.pVertexInputState = &vertexInput;
	info.pInputAssemblyState = &assembly;
	info.pViewportState = &viewport;
	info.pRasterizationState = &rasterization;
	info.pMultisampleState = &multisampling;
	info.pDepthStencilState = &depth;
	info.pColorBlendState = &blend;
	info.pDynamicState = &dynamic;
	info.layout = lit ? pipelineLayout : markerPipelineLayout;
	info.renderPass = context.render_pass;
	info.subpass = 0;
	const VkResult result =
		vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
	vkDestroyShaderModule(context.device, fragmentModule, nullptr);
	vkDestroyShaderModule(context.device, vertexModule, nullptr);
	return result == VK_SUCCESS;
}

bool createShadowPipeline() {
	const auto device = graphics::internal::context.device;
	const VkPushConstantRange lightProjection{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4)};
	VkPipelineLayoutCreateInfo layout{};
	layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	layout.setLayoutCount = 1;
	layout.pSetLayouts = &objectSetLayout;
	layout.pushConstantRangeCount = 1;
	layout.pPushConstantRanges = &lightProjection;
	if (vkCreatePipelineLayout(device, &layout, nullptr, &shadowPipelineLayout) != VK_SUCCESS)
		return false;

	const auto shader = graphics::readShader(std::string(OCTAHEDRON_SHADER_DIR) + "/shadow.vert.spv");
	const VkShaderModule module = graphics::createShaderModule(shader);
	if (module == VK_NULL_HANDLE)
		return false;
	const VkPipelineShaderStageCreateInfo stage{
		VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
		module, "main", nullptr};
	const VkVertexInputBindingDescription binding{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
	const VkVertexInputAttributeDescription position{
		0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)};
	VkPipelineVertexInputStateCreateInfo vertexInput{};
	vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertexInput.vertexBindingDescriptionCount = 1;
	vertexInput.pVertexBindingDescriptions = &binding;
	vertexInput.vertexAttributeDescriptionCount = 1;
	vertexInput.pVertexAttributeDescriptions = &position;
	VkPipelineInputAssemblyStateCreateInfo assembly{};
	assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	VkPipelineViewportStateCreateInfo viewport{};
	viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	viewport.viewportCount = 1;
	viewport.scissorCount = 1;
	VkPipelineRasterizationStateCreateInfo rasterization{};
	rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rasterization.polygonMode = VK_POLYGON_MODE_FILL;
	rasterization.cullMode = VK_CULL_MODE_NONE;
	rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterization.depthBiasEnable = VK_TRUE;
	rasterization.lineWidth = 1.0f;
	VkPipelineMultisampleStateCreateInfo multisampling{};
	multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	VkPipelineDepthStencilStateCreateInfo depth{};
	depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	depth.depthTestEnable = VK_TRUE;
	depth.depthWriteEnable = VK_TRUE;
	depth.depthCompareOp = VK_COMPARE_OP_LESS;
	const std::array<VkDynamicState, 3> dynamicStates{
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS};
	VkPipelineDynamicStateCreateInfo dynamic{};
	dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dynamic.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
	dynamic.pDynamicStates = dynamicStates.data();
	VkPipelineRenderingCreateInfo rendering{};
	rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
	rendering.depthAttachmentFormat = shadowDepthFormat;
	VkGraphicsPipelineCreateInfo info{};
	info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	info.pNext = &rendering;
	info.stageCount = 1;
	info.pStages = &stage;
	info.pVertexInputState = &vertexInput;
	info.pInputAssemblyState = &assembly;
	info.pViewportState = &viewport;
	info.pRasterizationState = &rasterization;
	info.pMultisampleState = &multisampling;
	info.pDepthStencilState = &depth;
	info.pDynamicState = &dynamic;
	info.layout = shadowPipelineLayout;
	const VkResult result =
		vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &shadowPipeline);
	vkDestroyShaderModule(device, module, nullptr);
	if (result != VK_SUCCESS)
		std::cerr << "Failed to create the shadow graphics pipeline\n";
	return result == VK_SUCCESS;
}

bool createPipelines() {
	auto device = graphics::internal::context.device;
	const std::array<VkDescriptorSetLayout, 2> layouts{sceneSetLayout, objectSetLayout};
	VkPipelineLayoutCreateInfo info{};
	info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	info.setLayoutCount = static_cast<uint32_t>(layouts.size());
	info.pSetLayouts = layouts.data();
	const VkPushConstantRange pushRange{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(EffectPush)};
	info.pushConstantRangeCount = 1;
	info.pPushConstantRanges = &pushRange;
	if (vkCreatePipelineLayout(device, &info, nullptr, &pipelineLayout) != VK_SUCCESS)
		return false;

	info.pushConstantRangeCount = 0;
	info.pPushConstantRanges = nullptr;
	if (vkCreatePipelineLayout(device, &info, nullptr, &markerPipelineLayout) != VK_SUCCESS)
		return false;
	return createPipeline(true, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, graphicsPipeline) &&
		   createPipeline(false, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, markerPipeline) &&
		   createPipeline(false, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, conePipeline) &&
		   createShadowPipeline();
}

void releaseResources() {
	auto &context = graphics::internal::context;
	if (context.device != VK_NULL_HANDLE) {
		vkDeviceWaitIdle(context.device);
		if (shadowPipeline != VK_NULL_HANDLE)
			vkDestroyPipeline(context.device, shadowPipeline, nullptr);
		if (shadowPipelineLayout != VK_NULL_HANDLE)
			vkDestroyPipelineLayout(context.device, shadowPipelineLayout, nullptr);
		if (graphicsPipeline != VK_NULL_HANDLE)
			vkDestroyPipeline(context.device, graphicsPipeline, nullptr);
		if (markerPipeline != VK_NULL_HANDLE)
			vkDestroyPipeline(context.device, markerPipeline, nullptr);
		if (conePipeline != VK_NULL_HANDLE)
			vkDestroyPipeline(context.device, conePipeline, nullptr);
		if (pipelineLayout != VK_NULL_HANDLE)
			vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
		if (markerPipelineLayout != VK_NULL_HANDLE)
			vkDestroyPipelineLayout(context.device, markerPipelineLayout, nullptr);
		if (descriptorPool != VK_NULL_HANDLE)
			vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
		if (shadowSampler != VK_NULL_HANDLE)
			vkDestroySampler(context.device, shadowSampler, nullptr);
		if (objectSetLayout != VK_NULL_HANDLE)
			vkDestroyDescriptorSetLayout(context.device, objectSetLayout, nullptr);
		if (sceneSetLayout != VK_NULL_HANDLE)
			vkDestroyDescriptorSetLayout(context.device, sceneSetLayout, nullptr);
	}
	for (auto &map : shadowMaps)
		graphics::destroyShadowMap(map);
	shadowPipeline = VK_NULL_HANDLE;
	shadowPipelineLayout = VK_NULL_HANDLE;
	shadowSampler = VK_NULL_HANDLE;
	shadowDepthFormat = VK_FORMAT_UNDEFINED;
	graphicsPipeline = VK_NULL_HANDLE;
	markerPipeline = VK_NULL_HANDLE;
	conePipeline = VK_NULL_HANDLE;
	pipelineLayout = VK_NULL_HANDLE;
	markerPipelineLayout = VK_NULL_HANDLE;
	descriptorPool = VK_NULL_HANDLE;
	objectSetLayout = VK_NULL_HANDLE;
	sceneSetLayout = VK_NULL_HANDLE;
	sceneDescriptorSet = VK_NULL_HANDLE;
	materialDescriptorSets.fill(VK_NULL_HANDLE);
	for (TextureMaterial& material : textureMaterials) {
		destroyTexture(material.albedo);
		destroyTexture(material.specular);
		destroyTexture(material.emissive);
	}
	destroyTexture(blackFallbackTexture);
	destroyBuffer(modelUniformBuffer);
	destroyBuffer(coneVertexBuffer);
	destroyBuffer(markerIndexBuffer);
	destroyBuffer(markerVertexBuffer);
	destroyBuffer(spotLightBuffer);
	destroyBuffer(pointLightBuffer);
	destroyBuffer(indexBuffer);
	destroyBuffer(vertexBuffer);
	destroyBuffer(sceneUniformBuffer);
	modelRecords.clear();
	modelUniformStride = 0;
	markerIndexCount = 0;
	coneVertexCount = 0;
}

void updateAnimation(double time) {
	if (!scene.animation.hasPreviousTime) {
		scene.animation.previousTime = time;
		scene.animation.hasPreviousTime = true;
	}
	const double elapsed = std::clamp(time - scene.animation.previousTime, 0.0, 0.1);
	scene.animation.previousTime = time;
	if (scene.animation.playing)
		scene.animation.time += elapsed * static_cast<double>(scene.animation.speed);
}

Mat4 modelMatrixFor(size_t objectIndex);

std::array<float, 3> *lightPosition(LightSelection selection) {
	if (selection.kind == LightKind::point && selection.index < scene.lighting.points.size())
		return &scene.lighting.points[selection.index].position;
	if (selection.kind == LightKind::spot && selection.index < scene.lighting.spots.size())
		return &scene.lighting.spots[selection.index].position;
	return nullptr;
}

void selectLight(LightKind kind, size_t index) {
	interaction.selected = {kind, index};
}

Mat4 cameraView() {
	return math::viewMatrix(fromArray(scene.camera.position), scene.camera.yaw * math::pi / 180.0f,
							scene.camera.pitch * math::pi / 180.0f);
}

void setLooking(bool looking) {
	if (interaction.looking == looking)
		return;
	interaction.looking = looking;
	glfwSetInputMode(inputWindow, GLFW_CURSOR, looking ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
	if (glfwRawMouseMotionSupported())
		glfwSetInputMode(inputWindow, GLFW_RAW_MOUSE_MOTION, looking);
	glfwGetCursorPos(inputWindow, &interaction.cursorX, &interaction.cursorY);
}

void updateFlight(float elapsed, bool look) {
	if (look) {
		double x, y;
		glfwGetCursorPos(inputWindow, &x, &y);
		scene.camera.yaw =
			std::remainder(scene.camera.yaw + static_cast<float>(x - interaction.cursorX) * 0.15f, 360.0f);
		scene.camera.pitch = std::clamp(
			scene.camera.pitch - static_cast<float>(y - interaction.cursorY) * 0.15f, -89.0f, 89.0f);
		interaction.cursorX = x;
		interaction.cursorY = y;
	}
	const Mat4 view = cameraView();
	const Vec3 forward{-view.at(2, 0), -view.at(2, 1), -view.at(2, 2)};
	const Vec3 right{view.at(0, 0), view.at(0, 1), view.at(0, 2)};
	const auto down = [&](int key) { return glfwGetKey(inputWindow, key) == GLFW_PRESS ? 1.0f : 0.0f; };
	Vec3 direction = math::add(math::multiply(forward, down(GLFW_KEY_W) - down(GLFW_KEY_S)),
							   math::multiply(right, down(GLFW_KEY_D) - down(GLFW_KEY_A)));

	if (math::dot(direction, direction) > 1.0e-6f) {
		const float speed = down(GLFW_KEY_LEFT_SHIFT) || down(GLFW_KEY_RIGHT_SHIFT) ? 9.0f : 3.0f;
		const Vec3 position = math::add(fromArray(scene.camera.position),
										math::multiply(math::normalize(direction), speed * elapsed));
		scene.camera.position = {position.x, position.y, position.z};
	}
}

void deleteSelectedLight() {
	if (!lightPosition(interaction.selected))
		return;
	if (interaction.selected.kind == LightKind::point)
		scene.lighting.points.erase(scene.lighting.points.begin() + interaction.selected.index);
	else
		scene.lighting.spots.erase(scene.lighting.spots.begin() + interaction.selected.index);
	interaction.selected = {};
	lightsDirty = true;
	lightMessage.clear();
}

void updateCamera(double time) {
	const float elapsed = static_cast<float>(std::clamp(time - interaction.previousTime, 0.0, 0.05));
	interaction.previousTime = time;
	if (!glfwGetWindowAttrib(inputWindow, GLFW_FOCUSED) || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
		setLooking(false);
		return;
	}
	const auto &io = ImGui::GetIO();
	if (interaction.looking && glfwGetMouseButton(inputWindow, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_RELEASE)
		setLooking(false);
	const bool overScene = io.MousePos.x >= sidebarRight && io.MousePos.x < io.DisplaySize.x &&
						   io.MousePos.y >= 0 && io.MousePos.y < io.DisplaySize.y;
	if (!interaction.looking && overScene && !io.WantCaptureMouse && !io.WantTextInput &&
		!ImGui::IsAnyItemActive() && ImGui::IsMouseClicked(ImGuiMouseButton_Right))
		setLooking(true);
	if (!io.WantTextInput)
		updateFlight(elapsed, interaction.looking);
}

void editVector(const char *label, std::array<float, 3> &value, float step = 0.05f) {
	ImGui::PushID(label);
	ImGui::TextUnformatted(label);
	ImGui::SetNextItemWidth(-1);
	ImGui::DragFloat3("##value", value.data(), step);
	ImGui::PopID();
}

void drawCameraControls() {
	ImGui::TextWrapped("WASD moves the camera while this window is focused. Hold RMB in the scene to look "
					   "around. Shift moves faster.");
	ImGui::Text("Position: %.2f  %.2f  %.2f", scene.camera.position[0], scene.camera.position[1],
				scene.camera.position[2]);
	int projection = static_cast<int>(scene.camera.projection);
	if (ImGui::Combo("Projection", &projection, "Perspective\0Orthographic\0")) {
		scene.camera.projection = static_cast<ProjectionMode>(projection);
	}
	if (scene.camera.projection == ProjectionMode::perspective)
		ImGui::SliderFloat("Vertical FOV", &scene.camera.fieldOfView, 15.0f, 110.0f, "%.0f deg");
	if (ImGui::Button("Reset camera"))
		scene.camera = Camera{};
}

void drawObjectControls() {
	editVector("Position", scene.model.position);
	editVector("Rotation in degrees", scene.model.rotation, 0.5f);
	ImGui::TextUnformatted("Scale along X Y Z");
	ImGui::SetNextItemWidth(-1);
	ImGui::DragFloat3("##scale", scene.model.scale.data(), 0.01f, 0.05f, 3.0f, "%.2f",
					  ImGuiSliderFlags_AlwaysClamp);
	ImGui::Checkbox("Show second octahedron", &scene.model.showCompanion);
	ImGui::Checkbox("Show floor", &scene.model.showFloor);
	const char* materialNames[] = {textureMaterials[0].name, textureMaterials[1].name,
									 textureMaterials[2].name};
	ImGui::SeparatorText("Surface textures");
	ImGui::Combo("Main octahedron", &selectedMaterial[main_object_index], materialNames,
				 static_cast<int>(textureMaterials.size()));
	ImGui::Combo("Second octahedron", &selectedMaterial[companion_object_index], materialNames,
				 static_cast<int>(textureMaterials.size()));
	ImGui::Combo("Floor", &selectedMaterial[2], materialNames,
				 static_cast<int>(textureMaterials.size()));
	ImGui::SeparatorText("Animation");
	ImGui::Checkbox("Play animation", &scene.animation.playing);
	ImGui::SliderFloat("Speed", &scene.animation.speed, 0.0f, 3.0f);
	ImGui::SliderFloat("Path radius", &scene.animation.radius, 0.0f, 1.5f);
	ImGui::SliderFloat("Path height", &scene.animation.height, 0.0f, 0.8f);
	if (ImGui::Button("Restart animation"))
		scene.animation.time = 0.0;
}

void drawMaterialControls() {
	ImGui::ColorEdit3("Texture tint", scene.material.albedo.data());
	ImGui::SliderFloat("Shininess", &scene.material.shininess, 1.0f, 128.0f, "%.0f");
	ImGui::SliderFloat("Specular strength", &scene.material.specularStrength, 0.0f, 2.0f);
	ImGui::SliderFloat("Emission strength", &scene.material.emissiveStrength, 0.0f, 4.0f);
	ImGui::Checkbox("Animated multi-sample on main object", &scene.material.animateTexture);
	ImGui::TextWrapped("Albedo and emission use sRGB images. Specular masks use linear values.");
}

void drawSelectedLightControls() {
	auto *position = lightPosition(interaction.selected);
	if (!position) {
		ImGui::TextWrapped("Choose a light from the list to edit its coordinates.");
		return;
	}
	ImGui::SeparatorText("Selected light");
	if (ImGui::Button("Delete")) {
		deleteSelectedLight();
		return;
	}
	ImGui::TextUnformatted("Position X / Y / Z");
	ImGui::SetNextItemWidth(-1);
	lightsDirty |= ImGui::InputFloat3("##position", position->data(), "%.3f");
	if (interaction.selected.kind == LightKind::point) {
		auto &light = scene.lighting.points[interaction.selected.index];
		lightsDirty |= ImGui::ColorEdit3("Color", light.color.data());
		lightsDirty |= ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 50.0f);
	} else {
		auto &light = scene.lighting.spots[interaction.selected.index];
		if (ImGui::Button("Aim at object")) {
			const Vec3 target = math::transformPoint(modelMatrixFor(0), {0, 0, 0});
			const Vec3 direction = math::normalize(math::subtract(target, fromArray(light.position)));
			light.direction = {direction.x, direction.y, direction.z};
			lightsDirty = true;
		}
		ImGui::TextUnformatted("Ray direction X / Y / Z");
		ImGui::SetNextItemWidth(-1);
		lightsDirty |= ImGui::InputFloat3("##direction", light.direction.data(), "%.3f");
		lightsDirty |= ImGui::ColorEdit3("Color", light.color.data());
		lightsDirty |= ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 50.0f);
		lightsDirty |= ImGui::SliderFloat("Inner angle", &light.innerAngleDegrees, 1.0f, 88.0f, "%.0f deg");
		const float minimumOuter = light.innerAngleDegrees + 1.0f;
		if (light.outerAngleDegrees < minimumOuter) {
			light.outerAngleDegrees = minimumOuter;
			lightsDirty = true;
		}
		lightsDirty |=
			ImGui::SliderFloat("Outer angle", &light.outerAngleDegrees, minimumOuter, 89.0f, "%.0f deg");
	}
}

void drawLightingControls() {
	if (ImGui::Button(scene.lighting.enabled ? "Turn lights off" : "Turn lights on"))
		scene.lighting.enabled = !scene.lighting.enabled;
	ImGui::Combo("Lighting mode", &scene.lighting.mode,
				 "Combined\0Directional only\0Point only\0Spot only\0Ambient only\0");
	if (ImGui::CollapsingHeader("Shadows")) {
		ImGui::Checkbox("Sun shadows", &scene.shadows.sunEnabled);
		ImGui::Checkbox("Spotlight shadows", &scene.shadows.spotEnabled);
		ImGui::SliderFloat("Sun coverage", &scene.shadows.sunCoverage, 2.0f, 24.0f, "%.1f units");
		ImGui::SliderFloat("Depth bias", &scene.shadows.depthBias, 0.0f, 8.0f, "%.2f");
	}
	if (ImGui::CollapsingHeader("Ambient and directional")) {
		ImGui::ColorEdit3("Ambient color", scene.lighting.ambientColor.data());
		ImGui::SliderFloat("Ambient intensity", &scene.lighting.ambientIntensity, 0.0f, 1.0f);
		ImGui::DragFloat3("Toward light", scene.lighting.direction.data(), 0.01f, -1.0f, 1.0f);
		ImGui::ColorEdit3("Directional color", scene.lighting.color.data());
		ImGui::SliderFloat("Directional intensity", &scene.lighting.intensity, 0.0f, 3.0f);
	}
	if (ImGui::Button("Add point light")) {
		if (scene.lighting.points.size() < maxPointLights) {
			PointLight light;
			const float angle = static_cast<float>(scene.lighting.points.size()) * 2.4f;
			light.position = {2.2f * std::cos(angle), 1.2f, 2.2f * std::sin(angle)};
			scene.lighting.points.push_back(light);
			selectLight(LightKind::point, scene.lighting.points.size() - 1);
			lightsDirty = true;
			lightMessage.clear();
		} else
			lightMessage = "The point-light buffer limit has been reached.";
	}
	ImGui::SameLine();
	if (ImGui::Button("Add spotlight")) {
		if (scene.lighting.spots.size() >= maxSpotLights)
			lightMessage = "The device spotlight limit has been reached.";
		else if (!ensureSpotShadowLayers(static_cast<uint32_t>(scene.lighting.spots.size() + 1)))
			lightMessage = "Unable to allocate another spotlight shadow map.";
		else {
			SpotLight light;
			const float angle = static_cast<float>(scene.lighting.spots.size()) * 2.4f;
			light.position = {2.5f * std::cos(angle), 2.8f, 2.5f * std::sin(angle)};
			const Vec3 direction = math::normalize(math::subtract(
				math::transformPoint(modelMatrixFor(0), {0, 0, 0}), fromArray(light.position)));
			light.direction = {direction.x, direction.y, direction.z};
			scene.lighting.spots.push_back(light);
			selectLight(LightKind::spot, scene.lighting.spots.size() - 1);
			lightsDirty = true;
			lightMessage.clear();
		}
	}
	if (ImGui::BeginListBox("##lights", ImVec2(-1, 110))) {
		for (size_t i = 0; i < scene.lighting.points.size(); ++i) {
			const std::string name = "Point " + std::to_string(i + 1);
			if (ImGui::Selectable(name.c_str(), interaction.selected.kind == LightKind::point &&
													interaction.selected.index == i))
				selectLight(LightKind::point, i);
		}
		for (size_t i = 0; i < scene.lighting.spots.size(); ++i) {
			const std::string name = "Spot " + std::to_string(i + 1);
			if (ImGui::Selectable(name.c_str(), interaction.selected.kind == LightKind::spot &&
													interaction.selected.index == i))
				selectLight(LightKind::spot, i);
		}
		ImGui::EndListBox();
	}
	drawSelectedLightControls();
	if (!lightMessage.empty())
		ImGui::TextWrapped("%s", lightMessage.c_str());
}

void drawControls() {
	const ImVec2 display = ImGui::GetIO().DisplaySize;
	const float width = std::clamp(display.x * 0.3f, 300.0f, 380.0f);
	ImGui::SetNextWindowPos(ImVec2(0, 0), ImGuiCond_Always);
	ImGui::SetNextWindowSize(ImVec2(width, display.y), ImGuiCond_Always);
	ImGui::Begin("Lab 4 controls", nullptr,
				 ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoTitleBar |
					 ImGuiWindowFlags_NoSavedSettings);
	sidebarRight = ImGui::GetWindowPos().x + ImGui::GetWindowSize().x;
	ImGui::SeparatorText("SHADOW MAPPING");
	const float settingsHeight = std::max(120.0f, ImGui::GetContentRegionAvail().y - 100.0f);
	ImGui::BeginChild("Settings", ImVec2(0, settingsHeight), false);
	ImGui::PushItemWidth(std::max(100.0f, width * 0.48f));
	if (ImGui::BeginTabBar("Settings tabs")) {
		if (ImGui::BeginTabItem("Camera")) {
			drawCameraControls();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Objects")) {
			drawObjectControls();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Material")) {
			drawMaterialControls();
			ImGui::EndTabItem();
		}
		if (ImGui::BeginTabItem("Lights")) {
			drawLightingControls();
			ImGui::EndTabItem();
		}
		ImGui::EndTabBar();
	}
	ImGui::PopItemWidth();
	ImGui::EndChild();
	ImGui::Separator();
	ImGui::Checkbox("Show light helpers", &scene.lighting.showSources);
	if (ImGui::Button("Reset scene")) {
		setLooking(false);
		interaction = Interaction{};
		scene = SceneState{};
		lightsDirty = true;
		lightMessage.clear();
	}
	ImGui::SameLine();
	ImGui::Text("%.0f FPS", ImGui::GetIO().Framerate);
	ImGui::End();
}

Mat4 modelMatrixFor(size_t objectIndex) {
	if (objectIndex == floor_object_index)
		return math::translationMatrix(0.0f, floorHeight, 0.0f);
	const double fullTurn = 2.0 * static_cast<double>(math::pi);
	const float t = static_cast<float>(std::remainder(scene.animation.time, fullTurn));
	const float mainSpin = static_cast<float>(std::remainder(0.65 * scene.animation.time, fullTurn));
	const float companionSpin = static_cast<float>(std::remainder(-0.45 * scene.animation.time, fullTurn));
	const Vec3 animationOffset{
		scene.animation.radius * (std::cos(t) - 1.0f),
		scene.animation.height * std::sin(2.0f * t),
		scene.animation.radius * 0.7f * std::sin(t),
	};
	const Vec3 mainPosition{
		scene.model.position[0] + animationOffset.x,
		scene.model.position[1] + animationOffset.y,
		scene.model.position[2] + animationOffset.z,
	};
	const Vec3 baseRotation = math::radiansFromDegrees(scene.model.rotation);
	const Vec3 mainRotation{
		baseRotation.x + 0.35f * std::sin(t),
		baseRotation.y + mainSpin,
		baseRotation.z + 0.25f * std::sin(2.0f * t),
	};

	if (objectIndex == 1) {
		return math::modelMatrix({-1.65f, 0.0f, -0.15f}, {-0.35f, -0.6f + companionSpin, 0.35f},
								 {0.52f, 0.52f, 0.52f});
	}
	return math::modelMatrix(mainPosition, mainRotation, fromArray(scene.model.scale));
}

void setShadowProjections(SceneUniform &sceneData, const Vec3 &towardSun) {
	if (scene.shadows.sunEnabled && sceneData.directionalColorIntensity[3] > 0.0f) {
		const Vec3 center{0.0f, floorHeight, 0.0f};
		const Vec3 eye = math::add(center, math::multiply(towardSun, 20.0f));
		const float halfWidth = scene.shadows.sunCoverage * 0.5f;
		sceneData.sunViewProjection = math::multiply(
			math::orthographicMatrix(halfWidth, halfWidth, 0.1f, 40.0f), math::lookAt(eye, center));
		sceneData.shadowEnabled[sunMapIndex] = 1;
	}
	sceneData.shadowEnabled[spotMapIndex] = scene.shadows.spotEnabled && sceneData.lightCounts[1] != 0;
}

bool updateUniforms(SceneUniform &sceneData) {
	auto &context = graphics::internal::context;
	if (!syncLightBuffers())
		return false;
	const uint32_t viewportX = sceneViewportX(context.swapchain_extent.width);
	const float aspect = static_cast<float>(context.swapchain_extent.width - viewportX) /
						 static_cast<float>(context.swapchain_extent.height);
	const Vec3 cameraPosition = fromArray(scene.camera.position);
	sceneData.view = math::viewMatrix(cameraPosition, scene.camera.yaw * math::pi / 180.0f,
									  scene.camera.pitch * math::pi / 180.0f);
	sceneData.projection = scene.camera.projection == ProjectionMode::perspective
							   ? math::perspectiveMatrix(aspect, scene.camera.fieldOfView)
							   : math::orthographicMatrix(aspect);
	sceneData.cameraPosition[0] = cameraPosition.x;
	sceneData.cameraPosition[1] = cameraPosition.y;
	sceneData.cameraPosition[2] = cameraPosition.z;
	sceneData.cameraPosition[3] = 1.0f;
	for (size_t i = 0; i < 3; ++i) {
		sceneData.ambientColorIntensity[i] = scene.lighting.ambientColor[i];
		sceneData.directionalColorIntensity[i] = scene.lighting.color[i];
	}
	sceneData.ambientColorIntensity[3] = scene.lighting.enabled ? scene.lighting.ambientIntensity : 0.0f;
	sceneData.directionalColorIntensity[3] = scene.lighting.enabled && scene.lighting.mode <= 1
												 ? scene.lighting.intensity : 0.0f;
	const Vec3 directionalDirection = math::normalize(fromArray(scene.lighting.direction));
	sceneData.directionalDirection[0] = directionalDirection.x;
	sceneData.directionalDirection[1] = directionalDirection.y;
	sceneData.directionalDirection[2] = directionalDirection.z;
	sceneData.lightCounts[0] = scene.lighting.enabled && (scene.lighting.mode == 0 || scene.lighting.mode == 2)
								   ? static_cast<uint32_t>(scene.lighting.points.size())
								   : 0;
	sceneData.lightCounts[1] = scene.lighting.enabled && (scene.lighting.mode == 0 || scene.lighting.mode == 3)
								   ? static_cast<uint32_t>(scene.lighting.spots.size())
								   : 0;
	setShadowProjections(sceneData, directionalDirection);
	if (!uploadBuffer(sceneUniformBuffer, &sceneData, sizeof(sceneData)))
		return false;
	size_t markerCount = 0;
	if (scene.lighting.showSources) {
		markerCount = scene.lighting.points.size() + scene.lighting.spots.size();
		if (interaction.selected.kind == LightKind::spot &&
			interaction.selected.index < scene.lighting.spots.size())
			markerCount += 2;
	}
	const size_t recordCount = object_count + markerCount;
	if (!ensureModelUniformCapacity(recordCount))
		return false;
	modelRecords.assign(recordCount, ObjectUniform{});
	const auto makeSurfaceRecord = [&](size_t index, const Mat4& model, float red, float green, float blue,
									   float specular, float emission) {
		ObjectUniform& record = modelRecords[index];
		record.model = model;
		record.albedo[0] = scene.material.albedo[0] * red;
		record.albedo[1] = scene.material.albedo[1] * green;
		record.albedo[2] = scene.material.albedo[2] * blue;
		record.albedo[3] = 1.0f;
		record.material[0] = scene.material.shininess;
		record.material[1] = specular;
		record.material[2] = emission;
	};
	makeSurfaceRecord(main_object_index, modelMatrixFor(0), 1.0f, 1.0f, 1.0f,
					  scene.material.specularStrength, scene.material.emissiveStrength);
	makeSurfaceRecord(companion_object_index, modelMatrixFor(1), 1.0f, 1.0f, 1.0f,
					  scene.material.specularStrength, scene.material.emissiveStrength);
	makeSurfaceRecord(floor_object_index, modelMatrixFor(floor_object_index), 1.0f, 1.0f, 1.0f,
					  scene.material.specularStrength * 0.35f, scene.material.emissiveStrength);
	const auto setMarkerRecord = [&](size_t index, const Mat4& model, const std::array<float, 3>& color) {
		ObjectUniform& marker = modelRecords[index];
		marker.model = model;
		marker.albedo[0] = std::clamp(color[0], 0.0f, 1.0f);
		marker.albedo[1] = std::clamp(color[1], 0.0f, 1.0f);
		marker.albedo[2] = std::clamp(color[2], 0.0f, 1.0f);
		marker.albedo[3] = 1.0f;
	};
	size_t record = object_count;
	if (scene.lighting.showSources) {
		for (const PointLight& light : scene.lighting.points)
			setMarkerRecord(record++, math::modelMatrix(fromArray(light.position), {0, 0, 0}, {0.13f, 0.13f, 0.13f}), light.color);
		for (size_t i = 0; i < scene.lighting.spots.size(); ++i) {
			const SpotLight& light = scene.lighting.spots[i];
			const Vec3 position = fromArray(light.position);
			const Vec3 direction = math::normalize(fromArray(light.direction));
			setMarkerRecord(record++, math::modelMatrix(position, {0, 0, 0}, {0.15f, 0.15f, 0.15f}), light.color);
			if (interaction.selected.kind != LightKind::spot || interaction.selected.index != i)
				continue;
			const float coneLength = 1.2f;
			const float outerRadius = coneLength * std::tan(light.outerAngleDegrees * math::pi / 180.0f);
			setMarkerRecord(record++, directionMatrix(position, direction, outerRadius, coneLength), {0.9f, 0.9f, 0.9f});
			const float innerRadius = coneLength * std::tan(light.innerAngleDegrees * math::pi / 180.0f);
			setMarkerRecord(record++, directionMatrix(position, direction, innerRadius, coneLength), light.color);
		}
	}
	for (size_t i = 0; i < modelRecords.size(); ++i) {
		const VkDeviceSize offset = modelUniformStride * i;
		std::memcpy(static_cast<std::byte*>(modelUniformBuffer.mapped) + offset, &modelRecords[i],
					sizeof(ObjectUniform));
	}
	const VkDeviceSize writtenBytes = modelUniformStride * modelRecords.size();
	if (vmaFlushAllocation(context.allocator, modelUniformBuffer.allocation, 0, writtenBytes) != VK_SUCCESS) {
		std::cerr << "Failed to flush the dynamic model buffer\n";
		return false;
	}
	return true;
}

uint32_t dynamicOffset(size_t recordIndex) {
	return static_cast<uint32_t>(modelUniformStride * recordIndex);
}

template <typename BindObject>
void drawSceneGeometry(VkCommandBuffer commandBuffer, uint32_t floorIndexCount, const BindObject &bindObject) {
	const VkDeviceSize vertexOffset = 0;
	vkCmdBindVertexBuffers(commandBuffer, 0, 1, &vertexBuffer.buffer, &vertexOffset);
	vkCmdBindIndexBuffer(commandBuffer, indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	bindObject(main_object_index);
	vkCmdDrawIndexed(commandBuffer, index_count, 1, 0, 0, 0);
	if (scene.model.showCompanion) {
		bindObject(companion_object_index);
		vkCmdDrawIndexed(commandBuffer, index_count, 1, 0, 0, 0);
	}
	if (floorIndexCount != 0) {
		bindObject(floor_object_index);
		vkCmdDrawIndexed(commandBuffer, floorIndexCount, 1, index_count, 24, 0);
	}
}

void renderShadowMap(VkCommandBuffer commandBuffer, VkImageView target, const Mat4 &viewProjection) {
	const VkRect2D area{{0, 0}, shadowExtent};
	VkRenderingAttachmentInfo depthAttachment{};
	depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	depthAttachment.imageView = target;
	depthAttachment.imageLayout = shadowWriteLayout;
	depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	depthAttachment.clearValue.depthStencil.depth = 1.0f;
	VkRenderingInfo rendering{};
	rendering.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	rendering.renderArea = area;
	rendering.layerCount = 1;
	rendering.pDepthAttachment = &depthAttachment;
	vkCmdBeginRendering(commandBuffer, &rendering);
	const VkViewport viewport{0.0f, 0.0f, static_cast<float>(shadowExtent.width),
							  static_cast<float>(shadowExtent.height), 0.0f, 1.0f};
	vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
	vkCmdSetViewport(commandBuffer, 0, 1, &viewport);
	vkCmdSetScissor(commandBuffer, 0, 1, &area);
	const float bias = scene.shadows.depthBias;
	vkCmdSetDepthBias(commandBuffer, 2.0f * bias, 0.0f, 1.5f * bias);
	vkCmdPushConstants(commandBuffer, shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0,
					   sizeof(Mat4), &viewProjection);
	const uint32_t floorIndexCount = scene.model.showFloor ? floorSideIndexCount : 0;
	drawSceneGeometry(commandBuffer, floorIndexCount, [commandBuffer](size_t objectIndex) {
		const uint32_t offset = dynamicOffset(objectIndex);
		vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipelineLayout,
								0, 1, &materialDescriptorSets[0], 1, &offset);
	});
	vkCmdEndRendering(commandBuffer);
}

void renderShadowMaps(VkCommandBuffer commandBuffer, const SceneUniform &sceneData) {
	transitionShadowMaps(commandBuffer, shadowReadLayout, shadowWriteLayout,
						VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, shadowDepthStages, VK_ACCESS_SHADER_READ_BIT,
						VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
	if (sceneData.shadowEnabled[sunMapIndex])
		renderShadowMap(commandBuffer, shadowMaps[sunMapIndex].view, sceneData.sunViewProjection);
	if (sceneData.shadowEnabled[spotMapIndex]) {
		for (size_t i = 0; i < spotData.size(); ++i) {
			if (spotData[i].colorIntensity[3] > 0.0f)
				renderShadowMap(commandBuffer, shadowMaps[spotMapIndex].layerViews[i], spotData[i].shadowViewProjection);
		}
	}
	transitionShadowMaps(commandBuffer, shadowWriteLayout, shadowReadLayout,
						shadowDepthStages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
						VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
}

bool isSrgbFormat(VkFormat format) {
	return format == VK_FORMAT_R8G8B8A8_SRGB || format == VK_FORMAT_B8G8R8A8_SRGB ||
		   format == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}

void bindMaterialRecord(VkCommandBuffer commandBuffer, size_t materialIndex, size_t recordIndex) {
	const std::array<VkDescriptorSet, 2> sets{{sceneDescriptorSet,
		materialDescriptorSets[std::min(materialIndex, materialDescriptorSets.size() - 1)]}};
	const uint32_t offset = dynamicOffset(recordIndex);
	vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0,
							static_cast<uint32_t>(sets.size()), sets.data(), 1, &offset);
	const uint32_t flags =
		static_cast<uint32_t>(scene.material.animateTexture && recordIndex == main_object_index) |
		(encodeOutputToSrgb ? 0u : 2u);
	const EffectPush effect{static_cast<float>(frameTime), 0.8f, flags, 3.0f};
	vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(effect), &effect);
}

void bindMarkerRecord(VkCommandBuffer commandBuffer, size_t recordIndex) {
	const std::array<VkDescriptorSet, 2> sets{{sceneDescriptorSet, materialDescriptorSets[0]}};
	const uint32_t offset = dynamicOffset(recordIndex);
	vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, markerPipelineLayout, 0,
							static_cast<uint32_t>(sets.size()), sets.data(), 1, &offset);
}

void drawLightVisualization(VkCommandBuffer commandBuffer) {
	if (!scene.lighting.showSources)
		return;
	const VkDeviceSize offset = 0;
	vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, markerPipeline);
	vkCmdBindVertexBuffers(commandBuffer, 0, 1, &markerVertexBuffer.buffer, &offset);
	vkCmdBindIndexBuffer(commandBuffer, markerIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	size_t record = object_count;
	for (const PointLight &light : scene.lighting.points) {
		(void)light;
		bindMarkerRecord(commandBuffer, record++);
		vkCmdDrawIndexed(commandBuffer, markerIndexCount, 1, 0, 0, 0);
	}
	for (size_t i = 0; i < scene.lighting.spots.size(); ++i) {
		const bool selected = interaction.selected.kind == LightKind::spot && interaction.selected.index == i;
		bindMarkerRecord(commandBuffer, record++);
		vkCmdDrawIndexed(commandBuffer, markerIndexCount, 1, 0, 0, 0);
		if (!selected)
			continue;
		bindMarkerRecord(commandBuffer, record++);
		vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, conePipeline);
		vkCmdBindVertexBuffers(commandBuffer, 0, 1, &coneVertexBuffer.buffer, &offset);
		vkCmdDraw(commandBuffer, coneVertexCount, 1, 0, 0);
		bindMarkerRecord(commandBuffer, record++);
		vkCmdDraw(commandBuffer, coneVertexCount, 1, 0, 0);
		vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, markerPipeline);
		vkCmdBindVertexBuffers(commandBuffer, 0, 1, &markerVertexBuffer.buffer, &offset);
		vkCmdBindIndexBuffer(commandBuffer, markerIndexBuffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	}
}

} // namespace

bool initialize(GLFWwindow *window) {
	inputWindow = window;
	interaction = Interaction{};
	const auto fail = []() {
		releaseResources();
		return false;
	};
	scene = SceneState{};
	selectedMaterial = {0, 1, 2};
	frameTime = 0.0;
	encodeOutputToSrgb = !isSrgbFormat(graphics::internal::context.swapchain_format);
	lightsDirty = true;
	const auto octahedron = geometry::makeOctahedronVertices();
	std::vector<Vertex> vertices(octahedron.begin(), octahedron.end());
	const std::array<Vec3, 4> floorCorners{{{-5, 0, -5}, {5, 0, -5}, {5, 0, 5}, {-5, 0, 5}}};
	for (float normalY : {1.0f, -1.0f}) {
		for (const Vec3 &p : floorCorners)
			vertices.push_back({{p.x, p.y, p.z}, {0, normalY, 0}, {p.x * 0.5f + 2.5f, p.z * 0.5f + 2.5f}});
	}
	std::vector<uint16_t> indices(geometry::octahedronIndices.begin(), geometry::octahedronIndices.end());
	indices.insert(indices.end(), floorIndices.begin(), floorIndices.end());
	if (!createDeviceLocalBuffer(vertices.data(), vertices.size() * sizeof(Vertex),
								  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertexBuffer))
		return fail();
	if (!createDeviceLocalBuffer(indices.data(), indices.size() * sizeof(uint16_t),
								  VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indexBuffer))
		return fail();
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
	maxPointLights = properties.limits.maxStorageBufferRange / sizeof(PointLightGpu);
	maxSpotLights = properties.limits.maxStorageBufferRange / sizeof(SpotLightGpu);
	if (!createHostBuffer(sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, sceneUniformBuffer))
		return fail();
	modelUniformStride = math::dynamicUniformStride(sizeof(ObjectUniform),
											 properties.limits.minUniformBufferOffsetAlignment);
	if (modelUniformStride == 0 || modelUniformStride > std::numeric_limits<uint32_t>::max() / object_count ||
		!createHostBuffer(modelUniformStride * object_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
						  modelUniformBuffer))
		return fail();
	if (!createMarkerGeometry())
		return fail();
	if (!ensureStorageCapacity(pointLightBuffer, scene.lighting.points.size(), sizeof(PointLightGpu), 1) ||
		!ensureStorageCapacity(spotLightBuffer, scene.lighting.spots.size(), sizeof(SpotLightGpu), 2))
		return fail();
	if (!createTextures() || !createShadowResources())
		return fail();
	if (!createDescriptorLayouts())
		return fail();
	if (!createPipelines())
		return fail();
	return true;
}

void shutdown() {
	if (inputWindow)
		glfwSetInputMode(inputWindow, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
	releaseResources();
}

void update(double time) {
	frameTime = time;
	updateAnimation(time);
	drawControls();
	updateCamera(time);
}

bool render(const graphics::internal::FrameData &fd) {
	auto &context = graphics::internal::context;
	if (graphicsPipeline == VK_NULL_HANDLE || fd.command_buffer == VK_NULL_HANDLE ||
		context.swapchain_extent.width == 0 || context.swapchain_extent.height == 0)
		return false;
	if (vkResetCommandBuffer(fd.command_buffer, 0) != VK_SUCCESS) {
		std::cerr << "Failed to reset the drawing command buffer\n";
		return false;
	}
	SceneUniform sceneData{};
	if (!updateUniforms(sceneData))
		return false;
	VkCommandBufferBeginInfo commandBegin{};
	commandBegin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	if (vkBeginCommandBuffer(fd.command_buffer, &commandBegin) != VK_SUCCESS) {
		std::cerr << "Failed to begin the application command buffer\n";
		return false;
	}
	renderShadowMaps(fd.command_buffer, sceneData);
	std::array<VkClearValue, 2> clearValues{};
	clearValues[0].color.float32[0] = 0.012f;
	clearValues[0].color.float32[1] = 0.017f;
	clearValues[0].color.float32[2] = 0.025f;
	clearValues[0].color.float32[3] = 1.0f;
	clearValues[1].depthStencil.depth = 1.0f;
	VkRenderPassBeginInfo renderBegin{};
	renderBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
	renderBegin.renderPass = context.render_pass;
	renderBegin.framebuffer = fd.framebuffer;
	renderBegin.renderArea.extent = context.swapchain_extent;
	renderBegin.clearValueCount = static_cast<uint32_t>(clearValues.size());
	renderBegin.pClearValues = clearValues.data();
	vkCmdBeginRenderPass(fd.command_buffer, &renderBegin, VK_SUBPASS_CONTENTS_INLINE);
	const uint32_t viewportX = sceneViewportX(context.swapchain_extent.width);
	const VkViewport viewport{
		.x = static_cast<float>(viewportX),
		.y = 0.0f,
		.width = static_cast<float>(context.swapchain_extent.width - viewportX),
		.height = static_cast<float>(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor{{static_cast<int32_t>(viewportX), 0},
						   {context.swapchain_extent.width - viewportX, context.swapchain_extent.height}};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline);
	const uint32_t floorIndexCount = scene.model.showFloor ? static_cast<uint32_t>(floorIndices.size()) : 0;
	drawSceneGeometry(fd.command_buffer, floorIndexCount, [commandBuffer = fd.command_buffer](size_t index) {
		bindMaterialRecord(commandBuffer, static_cast<size_t>(selectedMaterial[index]), index);
	});
	drawLightVisualization(fd.command_buffer);
	vkCmdEndRenderPass(fd.command_buffer);
	if (vkEndCommandBuffer(fd.command_buffer) != VK_SUCCESS) {
		std::cerr << "Failed to end the application command buffer\n";
		return false;
	}
	return true;
}

} // namespace application
