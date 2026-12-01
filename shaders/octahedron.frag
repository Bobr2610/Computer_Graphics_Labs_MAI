#version 450

struct PointLight {
    vec4 position;
    vec4 colorIntensity;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 colorIntensity;
    vec4 coneCosines;
    mat4 shadowViewProjection;
};

layout(set = 0, binding = 0, std140) uniform SceneData {
    mat4 view;
    mat4 projection;
    vec4 cameraPosition;
    vec4 ambientColorIntensity;
    vec4 directionalDirection;
    vec4 directionalColorIntensity;
    uvec4 lightCounts;
    mat4 sunViewProjection;
    uvec4 shadowEnabled;
} scene;

layout(set = 0, binding = 1, std430) readonly buffer PointLightBuffer {
    PointLight pointLights[];
};

layout(set = 0, binding = 2, std430) readonly buffer SpotLightBuffer {
    SpotLight spotLights[];
};

layout(set = 0, binding = 3) uniform sampler2DShadow sunShadowMap;
layout(set = 0, binding = 4) uniform sampler2DArrayShadow spotShadowMaps;

layout(set = 1, binding = 0, std140) uniform ObjectData {
    mat4 model;
    vec4 albedo;
    vec4 material;
} objectData;

layout(set = 1, binding = 1) uniform sampler2D albedoMap;
layout(set = 1, binding = 2) uniform sampler2D specularMap;
layout(set = 1, binding = 3) uniform sampler2D emissiveMap;

layout(push_constant) uniform SamplingEffect {
    float time;
    float strength;
    uint flags;
    float scale;
} effect;

layout(location = 0) in vec3 worldPosition;
layout(location = 1) in vec3 worldNormal;
layout(location = 2) in vec2 texCoord;
layout(location = 0) out vec4 outColor;

vec3 safeNormalize(vec3 value) {
    float squaredLength = dot(value, value);
    return squaredLength > 0.000001 ? value * inversesqrt(squaredLength) : vec3(0.0);
}

vec3 evaluateBlinnPhong(vec3 normal, vec3 viewDirection, vec3 lightDirection,
                        vec3 radiance, vec3 diffuseColor, vec3 specularColor,
                        float shininess) {
    float diffuseFactor = max(dot(normal, lightDirection), 0.0);
    vec3 halfDirection = safeNormalize(lightDirection + viewDirection);
    float specularFactor = diffuseFactor > 0.0
        ? pow(max(dot(normal, halfDirection), 0.0), shininess)
        : 0.0;
    return radiance * (diffuseColor * diffuseFactor + specularColor * specularFactor);
}

vec3 linearToSrgb(vec3 linearColor) {
    vec3 low = 12.92 * linearColor;
    vec3 high = 1.055 * pow(max(linearColor, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(high, low, lessThanEqual(linearColor, vec3(0.0031308)));
}

bool shadowCoordinates(mat4 viewProjection, out vec3 coordinates) {
    vec4 clip = viewProjection * vec4(worldPosition, 1.0);
    if (clip.w <= 0.0)
        return false;
    vec3 ndc = clip.xyz / clip.w;
    if (any(greaterThan(abs(ndc.xy), vec2(1.0))) || ndc.z < 0.0 || ndc.z >= 1.0)
        return false;
    coordinates = vec3(ndc.xy * 0.5 + 0.5, ndc.z);
    return true;
}

void main() {
    vec3 diffuseColor = texture(albedoMap, texCoord).rgb * objectData.albedo.rgb;
    if ((effect.flags & 1u) != 0u) {
        vec2 fromCenter = texCoord - vec2(0.5, 1.0 / 3.0);
        float distanceFromCenter = length(fromCenter);
        vec2 direction = fromCenter / max(distanceFromCenter, 0.0001);
        float rippleTime = mod(effect.time, 3.0);
        float wavePosition = distanceFromCenter - rippleTime * 0.4;
        float ripple = sin(wavePosition * 40.0) * exp(-wavePosition * wavePosition * 100.0)
            * (1.0 - smoothstep(2.0, 3.0, rippleTime));
        vec2 animatedOffset = direction * ripple * 0.045;
        vec3 shiftedSample = texture(albedoMap, texCoord + animatedOffset).rgb;
        vec3 scaledSample = texture(albedoMap, texCoord * effect.scale - animatedOffset).rgb;
        float colorWave = 1.0 + 0.25 * ripple;
        vec3 layeredColor = (diffuseColor + shiftedSample + scaledSample) / 3.0;
        diffuseColor = mix(diffuseColor, layeredColor, effect.strength) * colorWave;
    }

    vec3 normal = safeNormalize(worldNormal);
    vec3 viewDirection = safeNormalize(scene.cameraPosition.xyz - worldPosition);
    vec3 specularColor = texture(specularMap, texCoord).rgb * objectData.material.y;
    float shininess = max(objectData.material.x, 1.0);

    vec3 result = diffuseColor * scene.ambientColorIntensity.rgb * scene.ambientColorIntensity.a;
    vec3 directional = safeNormalize(scene.directionalDirection.xyz);
    vec3 coordinates;
    float sunVisibility = 1.0;
    if (scene.shadowEnabled.x != 0u && shadowCoordinates(scene.sunViewProjection, coordinates))
        sunVisibility = textureGrad(sunShadowMap, coordinates, vec2(0.0), vec2(0.0));
    result += evaluateBlinnPhong(normal, viewDirection, directional,
        scene.directionalColorIntensity.rgb * scene.directionalColorIntensity.a * sunVisibility,
        diffuseColor, specularColor, shininess);

    for (uint i = 0; i < scene.lightCounts.x; ++i) {
        vec3 toLight = pointLights[i].position.xyz - worldPosition;
        float distanceSquared = max(dot(toLight, toLight), 0.0001);
        vec3 lightDirection = toLight * inversesqrt(distanceSquared);
        vec3 radiance = pointLights[i].colorIntensity.rgb
            * pointLights[i].colorIntensity.a / distanceSquared;
        result += evaluateBlinnPhong(normal, viewDirection, lightDirection,
            radiance, diffuseColor, specularColor, shininess);
    }

    for (uint i = 0; i < scene.lightCounts.y; ++i) {
        vec3 fromLight = worldPosition - spotLights[i].position.xyz;
        float distanceSquared = max(dot(fromLight, fromLight), 0.0001);
        vec3 lightDirection = -fromLight * inversesqrt(distanceSquared);
        float coneCosine = dot(safeNormalize(fromLight), safeNormalize(spotLights[i].direction.xyz));
        float coneFactor = smoothstep(spotLights[i].coneCosines.y,
                                     spotLights[i].coneCosines.x, coneCosine);
        vec3 radiance = spotLights[i].colorIntensity.rgb
            * spotLights[i].colorIntensity.a * coneFactor / distanceSquared;
        if (scene.shadowEnabled.y != 0u && coneFactor > 0.0 && spotLights[i].colorIntensity.a > 0.0
                && shadowCoordinates(spotLights[i].shadowViewProjection, coordinates)) {
            vec4 lookup = vec4(coordinates.xy, float(i), coordinates.z);
            radiance *= textureGrad(spotShadowMaps, lookup, vec2(0.0), vec2(0.0));
        }
        result += evaluateBlinnPhong(normal, viewDirection, lightDirection,
            radiance, diffuseColor, specularColor, shininess);
    }

    result += texture(emissiveMap, texCoord).rgb * objectData.material.z;
    if ((effect.flags & 2u) != 0u)
        result = linearToSrgb(result);
    outColor = vec4(result, 1.0);
}
