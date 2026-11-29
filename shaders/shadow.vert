#version 450

layout(location = 0) in vec3 inPosition;

layout(set = 0, binding = 0, std140) uniform ObjectData {
    mat4 model;
} objectData;

layout(push_constant) uniform LightProjection {
    mat4 viewProjection;
} light;

void main() {
    gl_Position = light.viewProjection * objectData.model * vec4(inPosition, 1.0);
}
